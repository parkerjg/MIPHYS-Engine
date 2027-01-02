'use strict';
// One binary pipe per reader, no scratch copies. Only the columns needed
// for prompt sorting, unit-history validation and crystal indexing survive.
const fs = require('node:fs');
const {Prompts} = require('./prompts.cjs');
const utf8 = new TextDecoder('utf-8', {fatal:true});

function read(size) {
    const data = Buffer.allocUnsafe(size);
    let offset = 0;
    while (offset < size) {
        const got = fs.readSync(0, data, offset, size - offset);
        if (!got) throw Error('Truncated HM input frame');
        offset += got;
    }
    return data;
}

function receive() {
    return JSON.parse(utf8.decode(read(read(4).readUInt32LE(0))));
}

function send(data) {
    let offset = 0;
    while (offset < data.length)
        offset += fs.writeSync(1, data, offset, data.length - offset);
}

function fields(line) {
    if (!line.includes('"')) return line.split(',');
    const result = [];
    let quoted = false, word = '';
    for (let i = 0; i < line.length; ++i) {
        const c = line[i];
        if (c === '"') {
            if (quoted && line[i+1] === '"') { word += c; ++i; }
            else quoted = !quoted;
        } else if (c === ',' && !quoted) { result.push(word); word = ''; }
        else word += c;
    }
    if (quoted) throw Error('Unclosed CSV quote');
    result.push(word);
    return result;
}

const settings = receive();
const index = new Map(Object.entries(settings.lookup));
delete settings.lookup;
const keys = ['single_id','detector_id','detector_element_id','geometry','timestamp_ps',
    'energy_deposit_keV','x_mm','y_mm','experiment_fingerprint','reference_contract',
    'backend_event_id','ref_root','ref_pair','ref_kind','ref_truth','ref_object_scatter'];

function parse(data, frame) {
    const lines = utf8.decode(data).split(/\r?\n/);
    const header = fields(lines[0]);
    const positions = keys.map(k => header.indexOf(k));
    const weights = ['weight','event_weight','history_weight'].map(k => header.indexOf(k)).filter(i=>i>=0);
    if (new Set(header).size !== header.length || positions.some(i => i < 0))
        throw Error('Missing or duplicate measured singles columns');
    const rows = [];
    for (let i=1; i<lines.length; ++i) {
        if (!lines[i]) continue;
        const parts = fields(lines[i]);
        if (parts.length !== header.length || weights.some(j => Number(parts[j]) !== 1))
            throw Error('Malformed or weighted measured single');
        const row = {owned:frame.owned};
        for (let j=0; j<keys.length; ++j) row[keys[j]] = parts[positions[j]];
        row.index = index.get(row.detector_element_id);
        if (row.index === undefined || !row.single_id || !row.detector_id ||
            !row.detector_element_id.startsWith(row.detector_id + ':') ||
            row.geometry !== settings.geometry || row.reference_contract !== settings.contract ||
            row.experiment_fingerprint !== settings.fingerprint)
            throw Error('Unknown crystal or inconsistent measured single provenance: ' + row.detector_element_id);
        for (const key of ['timestamp_ps','energy_deposit_keV','x_mm','y_mm','backend_event_id']) {
            if (!row[key].trim() || !finiteNumber(row[key])) throw Error('Invalid single '+key);
            row[key] = Number(row[key]);
        }
        row.timestamp_ps += frame.offset;
        if (!Number.isFinite(row.timestamp_ps) || !Number.isSafeInteger(row.backend_event_id) ||
            row.backend_event_id < 0 || row.backend_event_id >= settings.events)
            throw Error('Invalid single timestamp or history ID');
        rows.push(row);
    }
    if (rows.length !== frame.rows) throw Error('Measured singles chunk count mismatch');
    return rows;
}

function finiteNumber(v) { return Number.isFinite(Number(v)); }

const width = 17, out = Buffer.allocUnsafe(65536*width);
let used = 0;
function flush() {
    if (!used) return;
    send(Buffer.from(JSON.stringify({events:used/width})+'\n'));
    send(out.subarray(0,used));
    used = 0;
}
function accept(a,b,dt,kind) {
    out.writeUInt32LE(a, used);
    out.writeUInt32LE(b, used+4);
    out.writeDoubleLE(dt, used+8);
    out.writeUInt8(settings.classes.indexOf(kind), used+16);
    used += width;
    if (used === out.length) flush();
}

let sorter;
for (;;) {
    const frame = receive();
    if (frame.stop) break;
    if (frame.first) sorter = new Prompts(settings, accept);
    sorter.append(parse(read(frame.bytes), frame));
    if (frame.last) sorter.finish();
    flush();
    send(Buffer.from(JSON.stringify({rejected:sorter.rejected,config:sorter.cfg})+'\n'));
}

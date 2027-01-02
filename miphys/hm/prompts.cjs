'use strict';
// Scientific prompt selection from MIPHYS WEBWORLD pet-coincidence-sorter.js
// (coincidence-sorter-1.2.0, SHA-256 c53a1c5eacb1e920e0ec7f22b8d574a61861f13da5721dc4f017a0bd614fcf69).
// Includes the classification, thresholds and multiple policies only. The
// streaming adapter omits diagnostic snapshots and retained singles.
function classifyReferencePair(a,b) {
    const contract=a?.reference_contract;
    if(!['miphys-g4-reference-v144','miphys-geant4-effects-v145'].includes(contract)||b?.reference_contract!==contract)return 'unknown';
    if(!a.experiment_fingerprint||a.experiment_fingerprint!==b.experiment_fingerprint)return 'unknown';
    const ea=Number(a.backend_event_id),eb=Number(b.backend_event_id);
    if(!Number.isSafeInteger(ea)||!Number.isSafeInteger(eb)||ea<0||eb<0)return 'unknown';
    if(ea!==eb)return 'random';
    if(Number(a.ref_truth)!==1||Number(b.ref_truth)!==1)return Number(a.ref_truth)===2||Number(b.ref_truth)===2?'mixed':'unknown';
    for(const r of [a,b])if(!/^\d+$/.test(String(r.ref_root))||Number(r.ref_root)<1||r.ref_pair==null||r.ref_pair===''||!Number.isSafeInteger(Number(r.ref_pair)))return 'unknown';
    if(![1,2].includes(Number(a.ref_kind))||Number(a.ref_kind)!==Number(b.ref_kind)||Number(a.ref_pair)<0||Number(a.ref_pair)!==Number(b.ref_pair))return 'other';
    if(String(a.ref_root)===String(b.ref_root))return 'same-photon';
    if(![0,1].includes(Number(a.ref_object_scatter))||![0,1].includes(Number(b.ref_object_scatter)))return 'unknown';
    return Number(a.ref_object_scatter)||Number(b.ref_object_scatter)?'scatter':'true';
}

const DEFAULT_CONFIG = Object.freeze({
    windowNs: 4,
    energyLowKeV: 425,
    energyHighKeV: 650,
    minSeparationDeg: 90,
    multiplePolicy: 'winner',
    delayedRandoms: false,
    delayedOffsetNs: 100,
    windowPolicy: 'first_single_fixed'
});
const finite = v => Number.isFinite(Number(v));
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function normalizeConfig(input = {}) {
    const cfg = { ...DEFAULT_CONFIG, ...(input || {}) };
    // Canonical experiment settings take precedence over legacy aliases.
    if (Array.isArray(cfg.energyWindowKeV) && cfg.energyWindowKeV.length === 2) {
        [cfg.energyLowKeV, cfg.energyHighKeV] = cfg.energyWindowKeV;
    }
    if (cfg.minimumDetectorSeparationDeg != null) cfg.minSeparationDeg = cfg.minimumDetectorSeparationDeg;
    if (cfg.delayedRandoms && typeof cfg.delayedRandoms === 'object') {
        const delayed = cfg.delayedRandoms;
        cfg.delayedRandoms = delayed.enabled === true;
        if (delayed.offsetNs != null) cfg.delayedOffsetNs = delayed.offsetNs;
    }
    // Return one effective schema; repeated normalization must be idempotent.
    delete cfg.energyWindowKeV;
    delete cfg.minimumDetectorSeparationDeg;
    cfg.windowNs = clamp(Number(cfg.windowNs) || DEFAULT_CONFIG.windowNs, 0.05, 50);
    cfg.energyLowKeV = clamp(Number(cfg.energyLowKeV) || 0, 0, 3000);
    cfg.energyHighKeV = clamp(Number(cfg.energyHighKeV) || 3000, 0, 3000);
    if (cfg.energyHighKeV < cfg.energyLowKeV) {
        [cfg.energyLowKeV, cfg.energyHighKeV] = [cfg.energyHighKeV, cfg.energyLowKeV];
    }
    cfg.minSeparationDeg = clamp(Number(cfg.minSeparationDeg) || 0, 0, 180);
    cfg.multiplePolicy = ['winner', 'reject', 'all'].includes(cfg.multiplePolicy)
        ? cfg.multiplePolicy
        : DEFAULT_CONFIG.multiplePolicy;
    cfg.delayedRandoms = !!cfg.delayedRandoms;
    cfg.delayedOffsetNs = clamp(Number(cfg.delayedOffsetNs) || DEFAULT_CONFIG.delayedOffsetNs, 10, 10000);
    cfg.windowPolicy = 'first_single_fixed';
    return cfg;
}

function singleKey(row) {
    return String(row?.single_id ?? '');
}

function detectorKey(row) {
    return String(row?.detector_id ?? '');
}

function timestampPs(row) {
    return Number(row?.timestamp_ps);
}

function energyKeV(row) {
    return Number(row?.energy_deposit_keV);
}

function sortedMeasuredSingles(rows) {
    return (rows || [])
        .filter(r => finite(r?.timestamp_ps))
        .slice()
        .sort((a, b) =>
            timestampPs(a) - timestampPs(b) ||
            detectorKey(a).localeCompare(detectorKey(b)) ||
            singleKey(a).localeCompare(singleKey(b))
        );
}

function angularSeparationDeg(a, b) {
    const aa = Math.atan2(Number(a?.y_mm) || 0, Number(a?.x_mm) || 0);
    const bb = Math.atan2(Number(b?.y_mm) || 0, Number(b?.x_mm) || 0);
    let d = Math.abs(aa - bb) * 180 / Math.PI;
    return d > 180 ? 360 - d : d;
}

function inspectStaticPair(a, b, cfg) {
    const da = detectorKey(a);
    const db = detectorKey(b);
    const ea = energyKeV(a);
    const eb = energyKeV(b);
    const out = {
        pass: false,
        reason: 'unknown',
        detectorA: da,
        detectorB: db,
        energyA: ea,
        energyB: eb,
        separationDeg: null
    };
    if (!da || !db) { out.reason = 'missing_detector'; return out; }
    if (da === db) { out.reason = 'same_detector'; return out; }
    if (!Number.isFinite(ea) || !Number.isFinite(eb)) { out.reason = 'invalid_energy'; return out; }
    if (ea < cfg.energyLowKeV || ea > cfg.energyHighKeV) { out.reason = 'energy_1'; return out; }
    if (eb < cfg.energyLowKeV || eb > cfg.energyHighKeV) { out.reason = 'energy_2'; return out; }
    if (a?.geometry === 'ring' || b?.geometry === 'ring') {
        out.separationDeg = angularSeparationDeg(a, b);
        if (out.separationDeg < cfg.minSeparationDeg) { out.reason = 'separation'; return out; }
    }
    out.pass = true;
    out.reason = 'pass';
    return out;
}

function pairScore(pair) {
    const dt = Math.abs(pair.dt_ps);
    const es = Math.abs(energyKeV(pair.a) + energyKeV(pair.b) - 1022);
    return [dt, es, singleKey(pair.a), singleKey(pair.b)];
}

function comparePairs(p, q) {
    const a = pairScore(p);
    const b = pairScore(q);
    if (a[0] !== b[0]) return a[0] - b[0];
    if (a[1] !== b[1]) return a[1] - b[1];
    const c = a[2].localeCompare(b[2]);
    return c || a[3].localeCompare(b[3]);
}

function choosePairs(pairs, cfg) {
    if (!pairs.length) return [];
    if (cfg.multiplePolicy === 'reject') return pairs.length === 1 ? pairs : [];
    if (cfg.multiplePolicy === 'all') return pairs.slice().sort(comparePairs);
    if (pairs.length === 1) return pairs;
    return [pairs.slice().sort(comparePairs)[0]];
}

// The ordering and gates follow tools/prepare_coincidences_v1.cjs. Ownership
// follows the first single of each fixed window, including overlap chunks.
// For #9 the caller supplies the entire globally chronological stream.
class Prompts {
    constructor(settings, accept) {
        this.cfg = normalizeConfig(settings.coincidence);
        this.accept = accept;
        this.rate = settings.rate;
        this.pending = [];
        this.open = [];
        this.last = this.high = this.busy = this.lastPrompt = -Infinity;
        this.rejected = 0;
    }

    commit() {
        const rows = this.open;
        this.open = [];
        if (!rows.length || !rows[0].owned) return;
        const pairs = [];
        for (let i = 0; i < rows.length; ++i) {
            for (let j = i + 1; j < rows.length; ++j) {
                const a = rows[i], b = rows[j];
                if (inspectStaticPair(a, b, this.cfg).pass)
                    pairs.push({a, b, dt_ps: timestampPs(b) - timestampPs(a)});
            }
        }
        const keep = choosePairs(pairs, this.cfg);
        if (this.rate) keep.sort((p,q) => timestampPs(p.a) - timestampPs(q.a) ||
            singleKey(p.a).localeCompare(singleKey(q.a)) || singleKey(p.b).localeCompare(singleKey(q.b)));
        for (const {a,b,dt_ps} of keep) {
            if (this.rate) {
                const t = timestampPs(a), tau = this.rate.coincidenceDeadTimeNs * 1000;
                if (t < this.lastPrompt) throw Error('Nonchronological coincidence processor input');
                this.lastPrompt = t;
                if (tau > 0) {
                    if (t < this.busy) {
                        this.rejected++;
                        if (this.rate.coincidenceDeadTimeMode === 'paralyzable') this.busy = t + tau;
                        continue;
                    }
                    this.busy = t + tau;
                }
            }
            this.accept(a.index, b.index, dt_ps, classifyReferencePair(a,b));
        }
    }

    flush() {
        const width = this.cfg.windowNs * 1000;
        for (const row of sortedMeasuredSingles(this.pending)) {
            if (row.timestamp_ps < this.last) throw Error('Out-of-order measured singles');
            if (this.open.length && row.timestamp_ps - this.open[0].timestamp_ps > width)
                this.commit();
            if (this.open.length >= 512) throw Error('Coincidence window exceeds 512 singles');
            this.open.push(row);
            this.last = row.timestamp_ps;
        }
        this.pending = [];
        this.high = -Infinity;
    }

    append(rows) {
        let low = Infinity, high = -Infinity;
        for (const r of rows) {
            low = Math.min(low, r.timestamp_ps);
            high = Math.max(high, r.timestamp_ps);
        }
        if (!rows.length) return;
        if (low > this.high) this.flush();
        // Only merge chunks with intersecting time spans. Reject pathological
        // streams before allocating an unbounded, globally sorted event list.
        if (this.pending.length + rows.length > 400000)
            throw Error('Overlapping chunk group exceeds 400000 singles. Supply WEBWORLD preparation.');
        this.high = Math.max(this.high, high);
        for (const r of rows) this.pending.push(r);
        if (this.rate) this.flush();
    }

    finish() {
        this.flush();
        this.commit();
    }
}
module.exports = {Prompts};

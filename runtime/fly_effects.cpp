// One native finite-face tracer. The dynamic path consumes the current
// nominal row immediately, keeping only detector addresses between passes.
#include "fly.cpp"
#include "miphys_saved_timing_v311.cpp"
#include "miphys_angular_weights.cpp"
#include <set>
#include <limits>
namespace {
struct Data {
    const double *geom,*xs,*zs,*surface,*centres,*rule;
    const L *excluded;
    const uint16_t *labels;
    const double *samples;
    const int *offsets;
    const double *edges;
    L ne;
    int bins;
    double sigma;
};
struct Cell {
    U v;
    double w=0;
    std::vector<double> timed;
    Cell(U voxel,int bins):v(voxel),timed(bins,0.){}
};
struct Work {
    Engine *e;
    const Data *data;
    int op,sub,nout,bins;
    const L *keys;
    const uint8_t *mask;
    const double *input;
    double *out;
    L *stats;
    std::set<L> destinations;
    std::vector<Cell*> ordered;
    double att;
    // Emit a redirected incident pair. Direction refers to nominal TOF.
    void accumulate(int dest,const Cell& c,double angular,bool reverse) {
        const double w=angular*att;
        if(op==2) {
            for(int s=0;s<8;s++)if(mask[dest]&(1<<s))
                out[L(s)*e->nv+c.v]+=input[L(s)*nout+dest]*c.w*w;
            return;
        }
        if(sub!=8 && !(mask[dest]&(1<<sub)))return;
        if(bins==0) {
            if(op==0)out[dest]+=c.w*w*input[c.v];
            else out[c.v]+=c.w*w*input[dest];
            return;
        }
        for(int b=0;b<bins;b++){
            const L idx=L(reverse?bins-1-b:b)*nout+dest;
            if(op==0)out[idx]+=c.timed[b]*w*input[c.v];
            else out[c.v]+=c.timed[b]*w*input[idx];
        }
    }
    int redirect(L oriented,const double* multiplier,int n) {
        if(n!=int(ordered.size()))return 1;
        const L key=oriented/2;
        if(op==3) {
            for(int i=0;i<n;i++)if(multiplier[i]>0 && ordered[i]->w>0) {
                destinations.insert(key);
                break;
            }
            return 0;
        }
        int dest=-1;
        for(int j=0;j<n;j++) {
            if(multiplier[j]==0 || ordered[j]->w==0)continue;
            if(!(multiplier[j]>0))return 1;
            if(dest<0) {
                auto it=std::lower_bound(keys,keys+nout,key);
                if(it==keys+nout || *it!=key)return 1;
                dest=int(it-keys);
                if(sub!=8 && op!=2 && !(mask[dest]&(1<<sub)))return 0;
            }
            accumulate(dest,*ordered[j],multiplier[j],oriented&1);
            ++stats[6];
        }
        return 0;
    }
    double fraction(const double *g,U v) const {
        double x=e->x.low+((v%e->x.count)+.5)*e->x.step;
        double y=e->y.low+((v/e->x.count)%e->y.count+.5)*e->y.step;
        double z=e->z.low+(v/e->plane+.5)*e->z.step;
        return std::clamp(g[0]+(x*g[1]+y*g[2]+z*g[3]),0.,1.);
    }
    int visit(int n,const U* pairs,const double* transmission);
};
thread_local Work *current=nullptr;
int redirect_row(L key,const double *values,int size) {
    return current->redirect(key,values,size);
}
int Work::visit(int n,const U* pairs,const double* transmission) {
    const auto &d=*data;
    bool angular=d.geom!=nullptr;
    if(op==0)std::fill(out,out+L(nout)*std::max(1,bins),0.);
    for(int i=0;i<n;i++){
        if(!angular && sub!=8 && op!=2 && !(mask[i]&(1<<sub)))continue;
        ++stats[0];
        att=transmission[i];
        if(op!=3 && att==0){++stats[1];continue;}
        U a=pairs[2*i],b=pairs[2*i+1];
        std::map<U,Cell> cells;
        e->trace(a,b,stats,[&](U v,double w,double lo,double hi,double length){
            if(!(w>0))return;
            auto& c=cells.try_emplace(v,v,bins).first->second;
            c.w+=w;
            if(!bins)return;
            // The common solid-angle normalization cancels on conditioning
            // by native voxel. Keep every subray's length and orientation.
            double left=(2*lo-1)*length/.299792458,right=(2*hi-1)*length/.299792458;
            double prev=0;
            for(int t=0;t<bins;t++){
                double next=average_cdf(d.edges[t+1],left,right,d.sigma);
                if(!std::isfinite(next)||next-prev< -1e-11)throw std::runtime_error("TOF probability");
                c.timed[t]+=w*std::max(0.,next-prev);
                prev=next;
            }
            ++stats[7];
        });
        for(auto& entry:cells){
            auto &c=entry.second;
            if(bins) {
                double sum=0;
                for(double p:c.timed)sum+=p;
                if(std::abs(sum-c.w)>3e-11*c.w)throw std::runtime_error("TOF closure");
            }
            if(!angular)accumulate(i,c,1.,false);
        }
        if(!angular)continue;
        // v313 uses native voxel centres, material-dependent quadrature,
        // and the same periodic crystal footprint in both directions.
        const double *g=d.geom+10*L(i);
        std::map<uint16_t,std::vector<std::pair<double,Cell*>>> groups;
        for(auto& entry:cells) {
            auto &c=entry.second;
            auto label=d.labels[c.v];
            if(label!=65535)groups[label].push_back({fraction(g,c.v),&c});
        }
        for(auto& entry:groups) {
            auto& group=entry.second;
            const int first=d.offsets[entry.first],count=d.offsets[entry.first+1]-first;
            if(count<1)return 5;
            std::stable_sort(group.begin(),group.end(),[](auto a,auto b){return a.first<b.first;});
            for(size_t l=0;l<group.size();l+=1024) {
                std::vector<double> frac;
                ordered.clear();
                for(size_t k=l;k<std::min(group.size(),l+1024);k++){
                    frac.push_back(group[k].first);
                    ordered.push_back(group[k].second);
                }
                int rc=build_weights(a,b,g,d.xs,e->nt*e->nf,d.zs,e->nz,e->nt,e->nf,
                    d.surface,d.samples+3*L(first),count,d.centres,d.rule,d.excluded,d.ne,
                    frac.data(),int(frac.size()),redirect_row);
                if(rc)return 6;
            }
        }
    }
    stats[3]=e->bytes;stats[4]=e->xyMap.size();stats[5]=e->zMap.size();
    return 0;
}
}
extern "C" int fly_stream(Engine *e,const Data *data,int op,int sub,int n,const U *pairs,
    const double *att,int nout,const L *keys,const uint8_t *mask,const double *in,
    double *out,L *stats,L **dest,L *count) {
    if(!e||!data||op<0||op>3||sub<0||sub>8||n<=0||!pairs||!att||!stats||current)return 1;
    if(op!=3 && (!in||!out||!mask||nout<=0||(!data->geom&&nout!=n)||(data->geom&&!keys)))return 2;
    if(op==3 && (!dest||!count||!data->geom))return 3;
    if(data->bins && (data->bins<3||data->bins>129||!data->edges||!(data->sigma>0)))return 4;
    try{
        Work w{e,data,op,sub,nout,op>=2?0:data->bins,keys,mask,in,out,stats};
        current=&w;
        int rc=w.visit(n,pairs,att);
        current=nullptr;
        if(rc)return rc;
        if(op==3) {
            *count=w.destinations.size();
            *dest=new L[*count];
            std::copy(w.destinations.begin(),w.destinations.end(),*dest);
        }
        return 0;
    }catch(...){current=nullptr;return 7;}
}
extern "C" void fly_release(L *dest){delete[] dest;}

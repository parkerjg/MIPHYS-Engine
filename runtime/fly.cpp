// Matrix-free 3D Siddon, single CPU per MPI rank. CPU24 entrance quadrature.
// A ring reuses XY crossings at different axial endpoints, and Z crossings
// at different transverse endpoints. Only the sorted 1D/2D intervals survive.
// Each matrix element is formed in FP64 when it is consumed. Never store G.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <unordered_map>
using U=uint32_t;
using L=uint64_t;
namespace {
struct End { double t; U voxel; };
struct Path {
    double begin=0, end=0;
    std::vector<End> cells;
};
using Four=std::array<Path,4>;
struct Axis {
    int count;
    double low, high, step;
    Axis(int n,double l,double w):count(n),low(l),high(l+w),step(w/n){}
    bool cut(double a,double d,double& lo,double& hi) const {
        if(d==0) return low<=a && a<high;
        double l=(low-a)/d,h=(high-a)/d;
        lo=std::max(lo,std::min(l,h));hi=std::min(hi,std::max(l,h));
        return lo<hi;
    }
    void add(double a,double d,double lo,double hi,std::vector<double>& v) const {
        if(d!=0) for(int k=1;k<count;k++) {
            double t=(low+k*step-a)/d;
            if(t>lo && t<hi)v.push_back(t);
        }
    }
    int cell(double a,double d,double mid) const {
        return std::clamp(int(std::floor((a+mid*d-low)/step)),0,count-1);
    }
};
struct Engine {
    Axis x,y,z;
    int nf,nt,nz;
    const double *nodes,*norm;
    double radius,area,density;
    U plane;
    L nv,bytes=0;
    std::unordered_map<L,Four> xyMap,zMap;
    Engine(const int* g,const double* p,const double* a,const double* b):
      x(g[0],p[0],p[3]),y(g[1],p[1],p[4]),z(g[2],p[2],p[5]),
      nf(g[3]),nt(g[4]),nz(g[5]),nodes(a),norm(b),
      radius(p[6]),area(p[7]),density(p[8]),plane(U(g[0])*g[1]),nv(L(plane)*g[2]) {}
    const double* node(U a,int i){return nodes+12*L(a)+3*i;}
    const double* face(U a){return norm+3*(a/nz/nt);}
    template<bool XY> const Four& paths(U a,U b){
        auto& cache=XY?xyMap:zMap;
        L key=XY?((L(a/nz)<<32)|(b/nz)):((L(a%nz)<<32)|(b%nz));
        auto it=cache.find(key);
        if(it!=cache.end())return it->second;
        auto& paths=cache[key];
        bytes+=sizeof(Four)+96;
        std::vector<double> cuts;
        for(int k=0;k<4;k++){
            const auto A=node(a,XY?2*(k>>1):k>>1);
            const auto B=node(b,XY?2*(k&1):k&1);
            double dx=B[0]-A[0],dy=B[1]-A[1],dz=B[2]-A[2],lo=0,hi=1;
            if(XY){
                if(!x.cut(A[0],dx,lo,hi)||!y.cut(A[1],dy,lo,hi))continue;
                for(int f=0;f<nf&&hi>lo;f++){
                    const double *n=norm+3*f;
                    double den=dx*n[0]+dy*n[1],dist=radius-A[0]*n[0]-A[1]*n[1];
                    if(den<0)lo=std::max(lo,dist/den);
                    else if(den>0)hi=std::min(hi,dist/den);
                    else if(dist<0)hi=0;
                }
            } else if(!z.cut(A[2],dz,lo,hi))continue;
            if(hi<=lo)continue;
            cuts.clear();
            if(XY){x.add(A[0],dx,lo,hi,cuts);y.add(A[1],dy,lo,hi,cuts);}
            else z.add(A[2],dz,lo,hi,cuts);
            cuts.push_back(hi);
            std::sort(cuts.begin(),cuts.end());
            auto &path=paths[k];
            path.begin=lo;path.end=hi;path.cells.reserve(cuts.size());
            for(double t:cuts){
                if(t<=lo)continue;
                double mid=(lo+t)*.5;
                U v=XY?x.cell(A[0],dx,mid)+U(x.count)*y.cell(A[1],dy,mid):plane*z.cell(A[2],dz,mid);
                path.cells.push_back({t,v});lo=t;
            }
            bytes+=sizeof(End)*path.cells.capacity();
        }
        if(bytes>192ull*1024*1024)throw std::runtime_error("Crossing storage exceeds rank limit");
        return paths;
    }
    // Expose the same sixteen subrays to the TOF and angular paths.
    template<class Visitor>
    void trace(U a, U b, L* stats, Visitor visit) {
            auto& xy=paths<true>(a,b);auto& zz=paths<false>(a,b);
            auto na=face(a),nb=face(b);
            for(int q=0;q<16;q++){
                int l=q>>2,r=q&3;
                auto& h=xy[(l&2)+(r>>1)];auto& v=zz[2*(l&1)+(r&1)];
                double prev=std::max(h.begin,v.begin),hi=std::min(h.end,v.end);
                if(hi<=prev)continue;
                auto A=node(a,l),B=node(b,r);
                double dx=B[0]-A[0],dy=B[1]-A[1],dz=B[2]-A[2];
                double d2=dx*dx+dy*dy+dz*dz,length=std::sqrt(d2),ux=dx/length,uy=dy/length;
                double wa=std::max(0.,-(ux*na[0]+uy*na[1])),wb=std::max(0.,ux*nb[0]+uy*nb[1]);
                double scale=area*area*wa*wb/(6.2831853071795864769*d2*density)/16;
                if(!(scale>0))continue;
                ++stats[2];
                auto H=h.cells.data(),V=v.cells.data();
                while(H->t<=prev)++H;
                while(V->t<=prev)++V;
                // The last endpoints are exactly h.end and v.end. For a
                // tiny interval around coincident planes re-evaluate the
                // original 3D midpoint (no sliver is dropped or merged).
                do{
                    double t=std::min(H->t,V->t),dt=t-prev;
                    U k=H->voxel+V->voxel;
                    if(dt<1e-10){
                        double mid=.5*(prev+t);
                        k=x.cell(A[0],dx,mid)+U(x.count)*y.cell(A[1],dy,mid)+plane*z.cell(A[2],dz,mid);
                    }
                    double w=(dt*length)*scale*density;
                    visit(k,w,prev,t,length);
                    if(H->t==t)++H;
                    if(V->t==t)++V;
                    prev=t;
                }while(prev<hi);
            }
    }
    // op=0 prediction, 1 transpose, 2 simultaneous subset sensitivities.
    template<int op>
    void apply(int rows,int sub,const U* pairs,const uint8_t* mask,const double* att,
               const double* input,double* output,L* stats) {
        const int bit=(op==2||sub==8)?255:(1<<sub);
        for(int i=0;i<rows;i++){
            if(op==0)output[i]=0;
            if(!(mask[i]&bit))continue;
            ++stats[0];
            double factor=op==1?input[i]*att[i]:0;
            if(att[i]==0 || (op==1 && factor==0)){++stats[1];continue;}
            int used=0;
            double* sens[8]; double mass[8];
            if(op==2){
                for(int s=0;s<8;s++)if(mask[i]&(1<<s)){
                    double m=input[L(s)*rows+i]*att[i];
                    if(m!=0){sens[used]=output+L(s)*nv;mass[used++]=m;}
                }
                if(!used){++stats[1];continue;}
            }
            U a=pairs[2*i],b=pairs[2*i+1];
            double sum=0;
            trace(a,b,stats,[&](U k,double w,double,double,double){
                    if(op==0)sum+=w*input[k];
                    if(op==1)output[k]+=factor*w;
                    if(op==2)for(int j=0;j<used;j++)sens[j][k]+=mass[j]*w;
            });
            if(op==0)output[i]=sum*att[i];
        }
        stats[3]=bytes;stats[4]=xyMap.size();stats[5]=zMap.size();
    }
};
}
extern "C" void* fly_new(const int* g,const double* p,const double* a,const double* b){
    try{return new Engine(g,p,a,b);}catch(...){return nullptr;}
}
extern "C" void fly_free(Engine* e){delete e;}
extern "C" int fly_apply(Engine* e,int op,int n,int sub,const U* pairs,const uint8_t* mask,
                         const double* att,const double* input,double* output,L* stats){
    if(!e||op<0||op>2||sub<0||sub>(op==0?8:7)||n<=0)return 1;
    try{
        if(op==0)e->apply<0>(n,sub,pairs,mask,att,input,output,stats);
        if(op==1)e->apply<1>(n,sub,pairs,mask,att,input,output,stats);
        if(op==2)e->apply<2>(n,sub,pairs,mask,att,input,output,stats);
        return 0;
    }catch(...){return 2;}
}

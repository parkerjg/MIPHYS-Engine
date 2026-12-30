// Factorized angular redistribution on an unfolded detector surface.
// No subrays, voxel intersections, material paths or expanded response matrix.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
struct Piece { double lo,hi,b,a; };
static std::vector<Piece> tent(double a,double b,double centre,double width) {
    std::vector<Piece> v; b-=centre;
    if(a==0) {double p=std::max(0.,1-std::abs(b)/width);if(p>0)v.push_back({0,1,p,0});return v;}
    for(int side: {-1,1}) {
        double x=((-1==side?-width:0)-b)/a,y=((-1==side?0:width)-b)/a;
        double lo=std::max(0.,std::min(x,y)),hi=std::min(1.,std::max(x,y));
        if(hi>lo)v.push_back({lo,hi,1-side*b/width,-side*a/width});
    }return v;
}
static bool allowed(uint32_t a,uint32_t b,int nt,int nz,const double *centres,const double *rule,const uint64_t *excluded,uint64_t ne,int n) {
    if(a/(nt*nz)==b/(nt*nz))return false;
    if(rule[0]!=0 && std::abs(int(a%nz)-int(b%nz))>rule[2])return false;
    if(rule[0]!=1) {
        double dx=centres[3*a]-centres[3*b],dy=centres[3*a+1]-centres[3*b+1],dz=std::abs(centres[3*a+2]-centres[3*b+2]);
        if(dz>std::hypot(dx,dy)*rule[1]+1e-10)return false;
    }
    uint64_t key=uint64_t(std::min(a,b))*n+std::max(a,b);
    return !std::binary_search(excluded,excluded+ne,key);
}
template<class F> static void candidates(uint32_t p,int nt,int nz,int nf,const double *xs,int nx,const double *zs,const double *surface,double ax,double bx,double az,double bz,F emit) {
    int ix=p/nz,iz=p%nz,face=ix/nt;double period=surface[2],w=surface[0],h=surface[1];
    double x0=xs[nf==2?ix%nt:ix],z0=zs[iz];
    double xmin=x0+std::min(bx,bx+ax)-w,xmax=x0+std::max(bx,bx+ax)+w;
    double zmin=z0+std::min(bz,bz+az)-h,zmax=z0+std::max(bz,bz+az)+h;
    auto za=std::lower_bound(zs,zs+nz,zmin),zb=std::upper_bound(zs,zs+nz,zmax);
    int klo=0,khi=0;
    if(period>0) {klo=int(std::floor((xmin-xs[nx-1])/period));khi=int(std::ceil((xmax-xs[0])/period));}
    for(int k=klo;k<=khi;k++) {
        double shift=k*period;
        auto xa=std::lower_bound(xs,xs+nx,xmin-shift),xb=std::upper_bound(xs,xs+nx,xmax-shift);
        for(auto xp=xa;xp!=xb;++xp)for(auto zp=za;zp!=zb;++zp) {
            uint32_t dest=(nf==2?face*nt+int(xp-xs):int(xp-xs))*nz+int(zp-zs);
            emit(dest,*xp+shift-x0,*zp-z0);
        }
    }
}
extern "C" int support313(uint64_t count,const uint32_t *pairs,const double *geom,const double *xs,int nx,const double *zs,int nz,int nt,int nf,const double *surface,double angle,const double *centres,const double *rule,const uint64_t *excluded,uint64_t ne,uint8_t *bits) {
    int n=nt*nz*nf;uint64_t stride=(n+7)/8;
    for(uint64_t p=0;p<count;p++) {
        uint32_t a=pairs[2*p],b=pairs[2*p+1];bits[a*stride+b/8]|=1u<<(b%8);
        for(int end=0;end<2;end++) {
            const double *j=geom+10*p+4+3*end;
            double mx=angle*std::hypot(j[0],j[1]),mz=angle*std::hypot(j[1],j[2]);
            if(!std::isfinite(mx+mz) || (surface[2]>0 && mx>=surface[2]/2))return -1;
            candidates(end?b:a,nt,nz,nf,xs,nx,zs,surface,2*mx,-mx,2*mz,-mz,[&](uint32_t dest,double,double){
                uint32_t other=end?a:b;
                if(allowed(dest,other,nt,nz,centres,rule,excluded,ne,n)) {auto l=std::min(dest,other),r=std::max(dest,other);bits[l*stride+r/8]|=1u<<(r%8);}
            });
        }
    }return 0;
}
// Prefix/difference buffers are (nvox+1, bins, 3); signed TOF orientation follows
// canonical detector ordering. The very same interval coefficients implement B.T.
extern "C" int64_t angular313(int transpose,uint32_t p0,uint32_t p1,const double *geom,const double *xs,int nx,const double *zs,int nz,int nt,int nf,const double *surface,const double *samples,int ns,const double *centres,const double *rule,const uint64_t *excluded,uint64_t ne,const double *t,int nv,const uint64_t *keys,uint64_t nk,int bins,const double *input,double *output) {
    int n=nt*nz*nf;int64_t intervals=0;bool missing=false;
    for(int end=0;end<2;end++) {
        const double *j=geom+4+3*end;uint32_t moving=end?p1:p0,other=end?p0:p1;
        for(int s=0;s<ns;s++) {
            double dx=j[0]*samples[3*s]+j[1]*samples[3*s+1],dz=j[1]*samples[3*s]+j[2]*samples[3*s+1],weight=.5*samples[3*s+2];
            double ax=end?-dx:dx,bx=end?dx:0,az=end?-dz:dz,bz=end?dz:0;
            candidates(moving,nt,nz,nf,xs,nx,zs,surface,ax,bx,az,bz,[&](uint32_t dest,double cx,double cz){
                if(!allowed(dest,other,nt,nz,centres,rule,excluded,ne,n))return;
                auto xx=tent(ax,bx,cx,surface[0]),zz=tent(az,bz,cz,surface[1]);
                uint64_t key=uint64_t(std::min(dest,other))*n+std::max(dest,other);bool reverse=end?(p0>dest):(dest>p1);
                auto k=std::lower_bound(keys,keys+nk,key);
                for(const auto& x:xx)for(const auto& z:zz) {
                    double lo=std::max(x.lo,z.lo),hi=std::min(x.hi,z.hi);if(hi<=lo)continue;
                    int first=std::lower_bound(t,t+nv,lo)-t,last=std::lower_bound(t,t+nv,hi)-t;
                    if(hi==1.)last=std::upper_bound(t,t+nv,hi)-t;
                    if(last<=first)continue;
                    if(k==keys+nk || *k!=key){missing=true;return;}
                    double c[3]={weight*x.b*z.b,weight*(x.a*z.b+x.b*z.a),weight*x.a*z.a};uint64_t row=k-keys;
                    for(int b=0;b<bins;b++) {
                        int ob=reverse?bins-1-b:b;
                        for(int power=0;power<3;power++) {
                            uint64_t l=(uint64_t(first)*bins+b)*3+power,r=(uint64_t(last)*bins+b)*3+power;
                            if(transpose){double v=c[power]*input[row*bins+ob];output[l]+=v;output[r]-=v;}
                            else output[row*bins+ob]+=c[power]*(input[r]-input[l]);
                        }
                    }intervals++;
                }
            });
        }
    }return missing?-2:intervals;
}

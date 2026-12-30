// Native saved-event TOF. No endpoints, planes, normals or intersection routines.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
struct XY { uint64_t t,bits;uint32_t n,first;int32_t dx,dy; };
struct Z { uint64_t t;uint16_t n,first;int32_t dz; };
static_assert(sizeof(XY)==32 && sizeof(Z)==16,"saved wire layout");
struct Segment { uint32_t row;double lo,hi,weight; };
static double phi(double x){return std::exp(-.5*x*x)/2.5066282746310005024;}
static double cdf(double x){return .5*std::erfc(-x/1.4142135623730950488);}
static double H(double x){return x*cdf(x)+phi(x);}
static double average_cdf(double edge,double lo,double hi,double sigma){
 if(std::isinf(edge))return edge<0?0.:1.;
 double mid=.5*(lo+hi),width=hi-lo,z=(edge-mid)/sigma,result;
 if(width<sigma*.01){double h=width/(2*sigma);result=cdf(z)+phi(z)*(-z*h*h/6+(3*z-z*z*z)*h*h*h*h/120);}
 else if(edge<mid)result=sigma*(H((edge-lo)/sigma)-H((edge-hi)/sigma))/width;
 else result=1-sigma*(H((hi-edge)/sigma)-H((lo-edge)/sigma))/width;
 return std::max(0.,std::min(1.,result));
}
extern "C" int timing311(const XY* x,const Z* z,const double* xt,const double* zt,
 const uint8_t* axes,const uint8_t* order,uint64_t order_bytes,const double* scales,
 const int32_t* grid,const uint32_t* overrides,uint32_t override_count,
 const double* bore,const int32_t* emission,const int32_t* offset,
 const uint32_t* vox,uint32_t rows,const double* edges,uint32_t bins,double fwhm,double* out){
 if(rows>65536||bins<3||bins>129||uint64_t(rows)*bins>8388608||!(fwhm>=1&&fwhm<=10000))return -10;
 for(uint32_t r=1;r<rows;r++)if(vox[r]<=vox[r-1])return -11;
 for(int k=0;k<3;k++)if(grid[k]<=0||emission[k]<=0||offset[k]<0||int64_t(offset[k])+emission[k]>grid[k])return -12;
 if(edges[0]!=-INFINITY||edges[bins]!=INFINITY)return -13;
 for(uint32_t k=1;k<=bins;k++)if(!(edges[k]>edges[k-1]))return -13;
 double weight_sum=0;
 for(int q=0;q<16;q++){if(!std::isfinite(scales[q])||scales[q]<=0||!std::isfinite(scales[q+16])||scales[q+16]<0)return -14;weight_sum+=scales[q+16];}
 if(std::abs(weight_sum-1)>1e-12)return -14;
 uint64_t bit=0;uint32_t ov=0;std::vector<double> denominator(rows,0.);std::vector<Segment> records;
 int64_t maximum=int64_t(grid[0])*grid[1]*grid[2];
 for(int a=0;a<4;a++)for(int b=0;b<4;b++){
  int q=4*a+b;auto &X=x[(a/2)*2+b/2];auto &Z=z[(a%2)*2+b%2];uint32_t i=0,j=0;
  if(X.n+Z.n>=4096)return -15;
  int64_t voxel=int64_t(X.first)+int64_t(Z.first)*grid[0]*grid[1];double previous=0.;
  int transverse=(a/2)*2+b/2;double enter=bore[2*transverse],leave=bore[2*transverse+1];
  if(!std::isfinite(enter)||!std::isfinite(leave)||enter<0||enter>1||leave<0||leave>1)return -16;
  for(uint32_t e=0;e<=X.n+Z.n;e++){
   bool axial=false;double t=1.;
   if(e<X.n+Z.n){if(bit/8>=order_bytes)return -17;axial=(order[bit/8]>>(bit%8))&1;bit++;
    if((axial&&j>=Z.n)||(!axial&&i>=X.n))return -18;t=axial?zt[Z.t+j]:xt[X.t+i];}
   if(!std::isfinite(t)||t<previous||t>1)return -19;
   if(t>previous){
    uint32_t key=(q<<12)|e;int64_t v=voxel;
    if(ov<override_count&&overrides[2*ov]==key){v=overrides[2*ov+1];ov++;}
    if(v<0||v>=maximum)return -20;
    int64_t xx=v%grid[0]-offset[0],yy=v/grid[0]%grid[1]-offset[1],zz=v/(int64_t(grid[0])*grid[1])-offset[2];
    double left=std::max(previous,enter),right=std::min(t,leave);
    if(right>left&&xx>=0&&xx<emission[0]&&yy>=0&&yy<emission[1]&&zz>=0&&zz<emission[2]){
     uint32_t native=uint32_t(xx+emission[0]*(yy+emission[1]*zz));auto found=std::lower_bound(vox,vox+rows,native);
     if(found!=vox+rows&&*found==native){uint32_t row=uint32_t(found-vox);double w=(right-left)*scales[q]*scales[q+16];denominator[row]+=w;
      records.push_back({row,(2*left-1)*scales[q]/.299792458,(2*right-1)*scales[q]/.299792458,w});}
    }
   }
   previous=t;
   if(e<X.n+Z.n){if(axial){voxel+=Z.dz;j++;}else{uint64_t pos=X.bits+i;bool axis=(axes[pos/8]>>(pos%8))&1;voxel+=axis?X.dy:X.dx;i++;}}
  }
 }
 if(ov!=override_count)return -21;
 std::fill(out,out+uint64_t(rows)*bins,0.);double sigma=fwhm/std::sqrt(8*std::log(2.));
 for(auto &s:records){double prev=0.;for(uint32_t k=0;k<bins;k++){
  double next=average_cdf(edges[k+1],s.lo,s.hi,sigma),p=next-prev;if(p< -1e-11||!std::isfinite(p))return -22;
  out[uint64_t(s.row)*bins+k]+=s.weight*std::max(0.,p);prev=next;}}
 for(uint32_t r=0;r<rows;r++){
  if(!(denominator[r]>0))return -23;double sum=0;
  for(uint32_t k=0;k<bins;k++){double &v=out[uint64_t(r)*bins+k];v/=denominator[r];sum+=v;}
  if(std::abs(sum-1)>3e-11)return -24;
 }
 return 0;
}

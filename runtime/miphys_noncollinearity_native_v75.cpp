// Deterministic acceleration of miphys_noncollinearity_geometry_v75.py.
// No fast-math, random sampling, coefficient pruning or alternate physics.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <exception>
#include <stdexcept>
struct Sample { uint32_t voxel; double x,y,z,p; };
struct Coefficient { uint32_t voxel; double p; };
// Per worker, O(grid) scratch is reused; only touched cells are reset. No sample
// positions leave C++ on the coefficient path. Compensated addition bounds the
// roundoff from replacing NumPy's grouped summation order.
struct VoxelAccumulator {
 std::vector<double> sums,correction;
 std::vector<uint8_t> seen;
 std::vector<uint32_t> touched;
 void reset(size_t n) {
  for(uint32_t v:touched){sums[v]=0;correction[v]=0;seen[v]=0;}
  touched.clear();
  if(sums.size()!=n){sums.assign(n,0);correction.assign(n,0);seen.assign(n,0);}
 }
 void add(uint32_t v,double p) {
  if(p==0)return;
  if(!seen[v]){seen[v]=1;touched.push_back(v);}
  double y=p-correction[v],t=sums[v]+y;
  correction[v]=(t-sums[v])-y;sums[v]=t;
 }
};
static thread_local VoxelAccumulator voxel_accumulator;
static double dot(const double *a,const double *b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static double rho(double l,double D,double c) { return 2*l*(D-l)/(std::sqrt(c*c+4*l*(D-l))+c); }
extern "C" void angular_free(void *p) { std::free(p); }
// Exact piecewise-constant native mu-map integral along straight photon legs.
// Affine positions are voxel centers; cells extend +/- 0.5 in index coordinates.
extern "C" int angular_voxel_transmission(const double *a,const double *b,uint64_t count,
 const double *inverse,const double *origin,const int *dims,const float *mu,double *out) {
 for(uint64_t row=0;row<count;row++) {
  double p[3],d[3],delta[3],len=0,enter=0,leave=1;
  for(int k=0;k<3;k++){delta[k]=b[3*row+k]-a[3*row+k];len+=delta[k]*delta[k];}
  len=std::sqrt(len);bool hit=true;
  for(int k=0;k<3;k++) {
   p[k]=.5;d[k]=0;
   for(int j=0;j<3;j++){p[k]+=inverse[3*k+j]*(a[3*row+j]-origin[j]);d[k]+=inverse[3*k+j]*delta[j];}
   if(d[k]==0){if(p[k]<0 || p[k]>=dims[k])hit=false;}
   else {double t0=-p[k]/d[k],t1=(dims[k]-p[k])/d[k];enter=std::max(enter,std::min(t0,t1));leave=std::min(leave,std::max(t0,t1));}
  }
  if(!hit || !(leave>enter) || len==0){out[row]=1;continue;}
  int ix[3],step[3];double next[3],dt[3];
  for(int k=0;k<3;k++) {
   double at=p[k]+enter*d[k];
   ix[k]=(int)std::floor(d[k]==0?at:std::nextafter(at,d[k]<0?-INFINITY:INFINITY));ix[k]=std::max(0,std::min(dims[k]-1,ix[k]));
   step[k]=d[k]>0?1:-1;
   if(d[k]==0){next[k]=dt[k]=INFINITY;}
   else {next[k]=((d[k]>0?ix[k]+1:ix[k])-p[k])/d[k];dt[k]=1/std::abs(d[k]);}
  }
  double t=enter,tau=0;int guard=0;
  while(t<leave) {
   if(++guard>dims[0]+dims[1]+dims[2]+10)return 1;
   double stop=std::min(leave,std::min(next[0],std::min(next[1],next[2])));
   if(stop>t)tau+=(stop-t)*mu[ix[0]+dims[0]*(ix[1]+dims[1]*ix[2])];
   if(stop>=leave)break;
   for(int k=0;k<3;k++)if(next[k]<=stop){ix[k]+=step[k];next[k]+=dt[k];}
   t=std::max(t,stop);
   if(ix[0]<0||ix[1]<0||ix[2]<0||ix[0]>=dims[0]||ix[1]>=dims[1]||ix[2]>=dims[2])break;
  }
  out[row]=std::exp(-tau*len/10.);
 }
 return 0;
}

// v79: exact constant-region hierarchy. A parent is uniform ONLY when every
// existing child has exactly the same float32 mu; no averaging or tolerance.
struct MuLevel { int dims[3]; std::vector<float> values; };
struct MuContext {
 double inverse[9],origin[3]; int dims[3]; const float *leaf;
 std::vector<MuLevel> levels; std::vector<uint8_t> spans; bool hierarchical;
 int grid[3];std::vector<int> edges[3],cell[3];std::vector<float> compact;
 float value(int level,int x,int y,int z) const {
  if(level==0)return compact[x+uint64_t(grid[0])*(y+uint64_t(grid[1])*z)];
  const auto &a=levels[level-1];return a.values[x+uint64_t(a.dims[0])*(y+uint64_t(a.dims[1])*z)];
 }
 void fill_spans(int level,int x,int y,int z) {
  const int size=1<<level;
  if(level==0 || std::isfinite(value(level,x,y,z))) {
   const int x0=x*size,x1=std::min((x+1)*size,grid[0]);
   for(int iz=z*size;iz<std::min((z+1)*size,grid[2]);iz++)
    for(int iy=y*size;iy<std::min((y+1)*size,grid[1]);iy++) {
     uint64_t offset=uint64_t(grid[0])*(iy+uint64_t(grid[1])*iz);
     std::fill(spans.begin()+offset+x0,spans.begin()+offset+x1,uint8_t(level));
    }
   return;
  }
  const int half=size/2;
  for(int dz=0;dz<2;dz++)for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++)
   if((2*x+dx)*half<grid[0] && (2*y+dy)*half<grid[1] && (2*z+dz)*half<grid[2])
    fill_spans(level-1,2*x+dx,2*y+dy,2*z+dz);
 }
 double transmission(const double *a,const double *b) const {
  if(!hierarchical){double out;int code=angular_voxel_transmission(a,b,1,inverse,origin,dims,leaf,&out);if(code)throw std::runtime_error("Voxel traversal failed");return out;}
  double p[3],d[3],delta[3],length=0,enter=0,leave=1;
  for(int k=0;k<3;k++){delta[k]=b[k]-a[k];length+=delta[k]*delta[k];}
  length=std::sqrt(length);
  for(int k=0;k<3;k++){
   p[k]=.5;d[k]=0;
   for(int j=0;j<3;j++){p[k]+=inverse[3*k+j]*(a[j]-origin[j]);d[k]+=inverse[3*k+j]*delta[j];}
   if(d[k]==0){if(p[k]<0 || p[k]>=dims[k])return 1.;}
   else {double t0=-p[k]/d[k],t1=(dims[k]-p[k])/d[k];enter=std::max(enter,std::min(t0,t1));leave=std::min(leave,std::max(t0,t1));}
  }
  if(!(leave>enter) || length==0)return 1.;
  // Dense one-byte lookup gives the largest exact uniform block containing a
  // cell. Jump to its exit directly; no recursive tree walk per photon/sample.
  int ix[3];double inv[3];
  for(int k=0;k<3;k++){
   double at=p[k]+enter*d[k];
   ix[k]=int(std::floor(at));if(d[k]<0 && at==ix[k])ix[k]--;
   ix[k]=std::max(0,std::min(dims[k]-1,ix[k]));
   inv[k]=d[k]==0?0:1./d[k];
  }
  double t=enter,tau=0;int guard=0;
  while(t<leave){
   if(++guard>dims[0]+dims[1]+dims[2]+10)throw std::runtime_error("Uniform-region traversal failed");
   int mapped[3]={cell[0][ix[0]],cell[1][ix[1]],cell[2][ix[2]]};
   uint64_t offset=mapped[0]+uint64_t(grid[0])*(mapped[1]+uint64_t(grid[1])*mapped[2]);
   int level=spans[offset],size=1<<level,boundary[3];double next[3];
   for(int k=0;k<3;k++){
    int lower=(mapped[k]>>level)<<level;
    boundary[k]=edges[k][d[k]>0?std::min(lower+size,grid[k]):lower];
    next[k]=d[k]==0?INFINITY:(boundary[k]-p[k])*inv[k];
   }
   double stop=std::min(leave,std::min(next[0],std::min(next[1],next[2])));
   // A representational boundary tie can yield a zero-width interval. Use the
   // original exact DDA for this ray rather than adding any geometric epsilon.
   if(!(stop>t)){
    double out;int code=angular_voxel_transmission(a,b,1,inverse,origin,dims,leaf,&out);
    if(code)throw std::runtime_error("Voxel traversal failed");return out;
   }
   tau+=(stop-t)*double(compact[offset]);
   if(stop>=leave)break;
   for(int k=0;k<3;k++){
    if(next[k]<=stop)ix[k]=d[k]>0?boundary[k]:boundary[k]-1;
    else if(d[k]!=0){double at=p[k]+stop*d[k];ix[k]=int(at);if(d[k]<0 && at==ix[k])ix[k]--;}
    ix[k]=std::max(0,std::min(dims[k]-1,ix[k]));
   }
   t=stop;
  }
  return std::exp(-tau*length/10.);
 }
};
extern "C" int angular_mu_create(const double *inverse,const double *origin,const int *dims,const float *mu,void **out) {
 *out=nullptr;MuContext *m=nullptr;
 try {
  m=new MuContext;std::copy(inverse,inverse+9,m->inverse);std::copy(origin,origin+3,m->origin);std::copy(dims,dims+3,m->dims);m->leaf=mu;
  uint64_t size=1;for(int k=0;k<3;k++){if(dims[k]<1)throw std::runtime_error("Invalid mu dimensions");size*=dims[k];}
  if(size>67108864)throw std::runtime_error("Mu volume exceeds existing limit");
  for(uint64_t i=0;i<size;i++)if(!std::isfinite(mu[i]) || mu[i]<0)throw std::runtime_error("Invalid mu value");
  // Remove redundant grid planes ONLY when both complete neighboring planes
  // are exactly equal. Keep the original boundary coordinates: no resampling,
  // interpolation, averaging, or change to either photon path.
  for(int axis=0;axis<3;axis++){
   m->edges[axis].push_back(0);uint64_t stride=axis==0?1:(axis==1?dims[0]:uint64_t(dims[0])*dims[1]);
   for(int plane=1;plane<dims[axis];plane++){
    bool same=true;
    if(axis==2)same=std::memcmp(mu+plane*stride,mu+(plane-1)*stride,stride*sizeof(float))==0;
    else if(axis==1){
     for(int z=0;z<dims[2] && same;z++){
      uint64_t start=uint64_t(dims[0])*(plane+uint64_t(dims[1])*z);
      same=std::memcmp(mu+start,mu+start-stride,uint64_t(dims[0])*sizeof(float))==0;
     }
    }else{
     for(int z=0;z<dims[2] && same;z++)for(int y=0;y<dims[1] && same;y++){
      uint64_t start=plane+uint64_t(dims[0])*(y+uint64_t(dims[1])*z);same=mu[start]==mu[start-1];
     }
    }
    if(!same)m->edges[axis].push_back(plane);
   }
   m->edges[axis].push_back(dims[axis]);m->grid[axis]=int(m->edges[axis].size())-1;
   m->cell[axis].resize(dims[axis]);
   for(int k=0;k<m->grid[axis];k++)std::fill(m->cell[axis].begin()+m->edges[axis][k],m->cell[axis].begin()+m->edges[axis][k+1],k);
  }
  uint64_t compressed_size=uint64_t(m->grid[0])*m->grid[1]*m->grid[2];m->compact.resize(compressed_size);
  for(int z=0;z<m->grid[2];z++)for(int y=0;y<m->grid[1];y++)for(int x=0;x<m->grid[0];x++)
   m->compact[x+uint64_t(m->grid[0])*(y+uint64_t(m->grid[1])*z)]=mu[m->edges[0][x]+uint64_t(dims[0])*(m->edges[1][y]+uint64_t(dims[1])*m->edges[2][z])];
  int shape[3]={m->grid[0],m->grid[1],m->grid[2]};int level=0;uint64_t firstUniform=0,firstCount=0;
  while(shape[0]>1 || shape[1]>1 || shape[2]>1){
   MuLevel next;for(int k=0;k<3;k++)next.dims[k]=(shape[k]+1)/2;
   next.values.resize(uint64_t(next.dims[0])*next.dims[1]*next.dims[2]);
   for(int z=0;z<next.dims[2];z++)for(int y=0;y<next.dims[1];y++)for(int x=0;x<next.dims[0];x++){
    float first=m->value(level,2*x,2*y,2*z);bool same=std::isfinite(first);
    for(int dz=0;dz<2 && same;dz++)for(int dy=0;dy<2 && same;dy++)for(int dx=0;dx<2 && same;dx++)
     if(2*x+dx<shape[0] && 2*y+dy<shape[1] && 2*z+dz<shape[2])same=m->value(level,2*x+dx,2*y+dy,2*z+dz)==first;
    next.values[x+uint64_t(next.dims[0])*(y+uint64_t(next.dims[1])*z)]=same?first:NAN;
    if(level==0){firstCount++;if(same)firstUniform++;}
   }
   std::copy(next.dims,next.dims+3,shape);m->levels.push_back(std::move(next));level++;
  }
  // Irregular uploaded maps retain the original exact DDA if hierarchy would
  // offer little skipping. Both routes use the same piecewise-constant map.
  m->hierarchical=firstCount==0 || firstUniform*2>=firstCount;
  if(m->hierarchical){m->spans.resize(compressed_size);m->fill_spans(int(m->levels.size()),0,0,0);}
  m->levels.clear();m->levels.shrink_to_fit();
  if(!m->hierarchical){m->compact.clear();m->compact.shrink_to_fit();}
  *out=m;return 0;
 }catch(...){delete m;return 1;}
}
extern "C" void angular_mu_free(void *mu){delete static_cast<MuContext*>(mu);}
extern "C" int angular_mu_mode(void *mu){return static_cast<MuContext*>(mu)->hierarchical?1:0;}
extern "C" int angular_mu_transmission(void *mu,const double *a,const double *b,uint64_t count,double *out){
 try{const auto *m=static_cast<const MuContext*>(mu);for(uint64_t i=0;i<count;i++)out[i]=m->transmission(a+3*i,b+3*i);return 0;}catch(...){return 1;}
}
static int angular_samples_impl(const double *a,const double *b,const double *na,const double *nb,
 const double *plane_normals,const double *offsets,int planes,const double *bore,int nbore,double bore_radius,
 const int *grid,const double *low,const double *spacing,double area,double volume,
 const double *angles,const double *weights,int radial,int azimuth,const double *gx,const double *gw,int path,
 const MuContext *mu,double face_divisor,Sample **output,uint64_t *count,
 const uint16_t *labels=nullptr,int material_label=-1,Coefficient **coefficients=nullptr) {
 *output=nullptr;*count=0;
 try {
  double u[3],v[3],w[3],D=0;
  for(int k=0;k<3;k++){u[k]=b[k]-a[k];D+=u[k]*u[k];}
  D=std::sqrt(D);if(!(D>0 && volume>0 && area>0))return 2;
  for(int k=0;k<3;k++)u[k]/=D;
  int axis=0;for(int k=1;k<3;k++)if(std::abs(u[k])<std::abs(u[axis]))axis=k;
  double reference[3]={0,0,0};reference[axis]=1;
  for(int k=0;k<3;k++)v[k]=u[(k+1)%3]*reference[(k+2)%3]-u[(k+2)%3]*reference[(k+1)%3];
  double vn=std::sqrt(dot(v,v));for(int k=0;k<3;k++)v[k]/=vn;
  for(int k=0;k<3;k++)w[k]=u[(k+1)%3]*v[(k+2)%3]-u[(k+2)%3]*v[(k+1)%3];
  const double pi=std::acos(-1.);std::vector<Sample> out;
  if(coefficients) {
   *coefficients=nullptr;uint64_t n=1;
   for(int k=0;k<3;k++){if(grid[k]<=0)return 2;n*=uint64_t(grid[k]);}
   if(n>UINT32_MAX || !(face_divisor>0))return 2;
   voxel_accumulator.reset(size_t(n));
  }
  // Plane projections and azimuth directions do not depend on angular radius.
  // Compute them once using the identical floating-point expressions.
  std::vector<double> plane_h(planes),plane_u(planes),directions(3*azimuth),plane_e(size_t(planes)*azimuth);
  for(int plane=0;plane<planes;plane++) {
   const double *n=plane_normals+3*plane;plane_h[plane]=offsets[plane]-dot(n,a);plane_u[plane]=dot(n,u);
  }
  for(int ip=0;ip<azimuth;ip++) {
   const double phi=(ip+.5)*2*pi/azimuth;double *e=directions.data()+3*ip;
   for(int k=0;k<3;k++)e[k]=std::cos(phi)*v[k]+std::sin(phi)*w[k];
   for(int plane=0;plane<planes;plane++)plane_e[size_t(ip)*planes+plane]=dot(plane_normals+3*plane,e);
  }
  for(int ir=0;ir<radial;ir++) {
   const double delta=angles[ir],sin_delta=std::sin(delta),c=D/std::tan(delta);
   if(!(delta>0 && delta<pi/2))return 3;
   for(int ip=0;ip<azimuth;ip++) {
    const double *e=directions.data()+3*ip;
    std::vector<double> cuts={0,D};cuts.reserve(2*planes+2);
    for(int plane=0;plane<planes;plane++) {
     double h=plane_h[plane],U=plane_u[plane],E=plane_e[size_t(ip)*planes+plane];
     auto add=[&](double l) {
      if(l>0 && l<D && std::isfinite(l) && std::abs(U*l+E*rho(l,D,c)-h)<1e-7)cuts.push_back(l);
     };
     if(std::abs(E)<1e-14) {if(std::abs(U)>1e-14)add(h/U);continue;}
     double A=U*U+E*E,B=-2*h*U-c*E*U-D*E*E,C=h*h+c*E*h,disc=B*B-4*A*C;
     if(!(A>1e-28 && disc>=0))continue;
     double q=-.5*(B+std::copysign(std::sqrt(disc),B));add(q/A);if(q!=0)add(C/q);
    }
    std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    for(size_t ic=1;ic<cuts.size();ic++) {
     double l0=cuts[ic-1],l1=cuts[ic],mid=(l0+l1)/2;if(l1-l0<=1e-10)continue;
     double rm=rho(mid,D,c),xm[3];int ijk[3];bool good=true;
     for(int k=0;k<3;k++) {xm[k]=a[k]+mid*u[k]+rm*e[k];ijk[k]=(int)std::floor((xm[k]-low[k])/spacing[k]);if(ijk[k]<0 || ijk[k]>=grid[k])good=false;}
     if(!good)continue;
     for(int k=0;k<nbore;k++)if(dot(xm,bore+3*k)>bore_radius+1e-9)good=false;
     if(!good)continue;
     uint32_t voxel=(uint32_t)(ijk[0]+grid[0]*(ijk[1]+grid[1]*ijk[2]));
     // This is exactly the material selection formerly applied after sorting
     // and component assembly, independent of activity or measured counts.
     if(labels && labels[voxel]!=material_label)continue;
     for(int ig=0;ig<path;ig++) {
      double l=mid+(l1-l0)*gx[ig]/2,dl=(l1-l0)*gw[ig]/2,r=rho(l,D,c),x[3],da[3],db[3];
      for(int k=0;k<3;k++){x[k]=a[k]+l*u[k]+r*e[k];da[k]=x[k]-a[k];db[k]=x[k]-b[k];}
      double r1=std::sqrt(dot(da,da)),r2=std::sqrt(dot(db,db));
      double ca=std::max(0.,-dot(da,na)/r1),cb=std::max(0.,-dot(db,nb)/r2);
      double dr=D/(sin_delta*sin_delta)*r/(2*r+c),jac=r*dr/sin_delta;
      double p=dl*jac*ca*cb*area*area/(2*pi*r1*r1*r2*r2*volume)*weights[ir]/azimuth;
      if(!std::isfinite(p) || p<0)return 4;
      if(mu || coefficients)p/=face_divisor;
      if(mu)p*=mu->transmission(a,x)*mu->transmission(x,b);
      if(coefficients)voxel_accumulator.add(voxel,p);
      else out.push_back({voxel,x[0],x[1],x[2],p});
     }
    }
   }
  }
  if(coefficients) {
   auto &ids=voxel_accumulator.touched;std::sort(ids.begin(),ids.end());
   if(ids.size()>SIZE_MAX/sizeof(Coefficient))return 5;
   if(!ids.empty()) {
    *coefficients=(Coefficient*)std::malloc(ids.size()*sizeof(Coefficient));if(!*coefficients)return 6;
    for(size_t k=0;k<ids.size();k++)(*coefficients)[k]={ids[k],voxel_accumulator.sums[ids[k]]};
   }
   *count=ids.size();return 0;
  }
  if(out.size()>SIZE_MAX/sizeof(Sample))return 5;
  if(!out.empty()) {
   *output=(Sample*)std::malloc(out.size()*sizeof(Sample));if(!*output)return 6;
   std::memcpy(*output,out.data(),out.size()*sizeof(Sample));
  }
  *count=out.size();return 0;
 } catch(const std::exception&) {return 7;}
}

#define ANGULAR_ARGS const double *a,const double *b,const double *na,const double *nb, \
 const double *plane_normals,const double *offsets,int planes,const double *bore,int nbore,double bore_radius, \
 const int *grid,const double *low,const double *spacing,double area,double volume, \
 const double *angles,const double *weights,int radial,int azimuth,const double *gx,const double *gw,int path
#define ANGULAR_VALUES a,b,na,nb,plane_normals,offsets,planes,bore,nbore,bore_radius,grid,low,spacing,area,volume,angles,weights,radial,azimuth,gx,gw,path
extern "C" int angular_samples(ANGULAR_ARGS,Sample **output,uint64_t *count){
 return angular_samples_impl(ANGULAR_VALUES,nullptr,1.,output,count);
}
extern "C" int angular_samples_attenuated(ANGULAR_ARGS,void *mu,double face_divisor,Sample **output,uint64_t *count){
 if(!mu || !(face_divisor>0))return 8;
 return angular_samples_impl(ANGULAR_VALUES,static_cast<const MuContext*>(mu),face_divisor,output,count);
}

extern "C" int angular_coefficients(ANGULAR_ARGS,void *mu,double face_divisor,
 const uint16_t *labels,int material_label,Coefficient **output,uint64_t *count) {
 if((labels && (material_label<0 || material_label>65535)) || !(face_divisor>0))return 8;
 Sample *unused=nullptr;*output=nullptr;
 return angular_samples_impl(ANGULAR_VALUES,static_cast<const MuContext*>(mu),face_divisor,
  &unused,count,labels,material_label,output);
}

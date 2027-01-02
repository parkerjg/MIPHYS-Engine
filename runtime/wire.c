#include <mpi.h>
#include <stdint.h>

/* Point-to-point messages and broadcasts share one MPI lifetime. */
int begin(int *rank, int *size) {
    int level;
    if (MPI_Init_thread(0,0,MPI_THREAD_FUNNELED,&level) || level<MPI_THREAD_FUNNELED) return 1;
    if (MPI_Comm_rank(MPI_COMM_WORLD,rank)) return 1;
    return MPI_Comm_size(MPI_COMM_WORLD,size);
}
int move(void *buf, uint64_t bytes, int peer, int sending) {
    char *p=(char*)buf;
    while (bytes) {
        int n=bytes > (1u<<26) ? (1u<<26) : (int)bytes;
        MPI_Status status;
        int rc=sending ? MPI_Send(p,n,MPI_BYTE,peer,10,MPI_COMM_WORLD)
                       : MPI_Recv(p,n,MPI_BYTE,peer,10,MPI_COMM_WORLD,&status);
        if(rc) return rc;
        if(!sending){int got; if(MPI_Get_count(&status,MPI_BYTE,&got)||got!=n)return 1;}
        p+=n; bytes-=n;
    }
    return 0;
}
/* A logical subset uses the same image on every rank. Leave the collective
   topology to the local MPI implementation. No floating point reduction. */
int broadcast_image(void *buf, uint64_t bytes) {
    char *p=(char*)buf;
    while (bytes) {
        int n=bytes > (1u<<26) ? (1u<<26) : (int)bytes;
        int rc=MPI_Bcast(p,n,MPI_BYTE,0,MPI_COMM_WORLD);
        if (rc) return rc;
        p+=n; bytes-=n;
    }
    return 0;
}
int done(void){return MPI_Finalize();}
void die(void){MPI_Abort(MPI_COMM_WORLD,1);}

#include <stdlib.h>
/* Post all worker receives before rank zero starts its own projection.
   Identical per-source chunking on the sender and receiver supports >2 GiB. */
typedef struct { int count; MPI_Request requests[]; } Pending;
static void *post_chunks(void *buf, uint64_t bytes, int peer, int send) {
    const int chunk=1<<26;
    int count=(int)((bytes+chunk-1)/chunk);
    Pending *p=malloc(sizeof(Pending)+(size_t)count*sizeof(MPI_Request));
    if(!p) return NULL;
    p->count=count;
    for(int i=0; i<count; ++i) {
        int n=bytes>chunk?chunk:(int)bytes;
        char *part=(char*)buf+(uint64_t)i*chunk;
        int rc=send ? MPI_Isend(part,n,MPI_BYTE,peer,10,MPI_COMM_WORLD,&p->requests[i])
                    : MPI_Irecv(part,n,MPI_BYTE,peer,10,MPI_COMM_WORLD,&p->requests[i]);
        if(rc)
            MPI_Abort(MPI_COMM_WORLD,1);
        bytes-=n;
    }
    return p;
}
void *post_receive(void *buf,uint64_t bytes,int peer){return post_chunks(buf,bytes,peer,0);}
void *post_send(void *buf,uint64_t bytes,int peer){return post_chunks(buf,bytes,peer,1);}
int finish_receive(Pending *p) {
    if(!p) return 1;
    int rc=0;
    for(int i=0;i<p->count && !rc;++i) {
        MPI_Status status;
        rc=MPI_Wait(&p->requests[i],&status);
    }
    free(p);
    return rc;
}

/* Acquisition workers announce a completed detector map directly to root. */
int ready_worker(void) {
    MPI_Status status;
    if (MPI_Probe(MPI_ANY_SOURCE,10,MPI_COMM_WORLD,&status)) return -1;
    return status.MPI_SOURCE;
}

/* Prevent a stage receipt from matching an in-flight MPI_ANY_SOURCE tile. */
int stage_barrier(void) { return MPI_Barrier(MPI_COMM_WORLD); }

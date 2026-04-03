
#include "globals.hpp"
#include "graph.cuh"
#include "subgraph.cuh"


__global__ void bfs_kernel(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdge *edgeList,
							uint64_t *outDegree,
							unsigned int *value,
							//bool *finished,
							bool *label1,
							bool *label2);

__global__ void cc_kernel(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdge *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							//bool *finished,
							bool *label1,
							bool *label2);

__global__ void sssp_kernel(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdgeWeighted *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							//bool *finished,
							bool *label1,
							bool *label2);

__global__ void sswp_kernel(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdgeWeighted *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							//bool *finished,
							bool *label1,
							bool *label2);

__global__ void pr_kernel(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdge *edgeList,
							uint64_t *outDegree,
							float *dist,
							float *delta,
							//bool *finished,
							float acc);

__global__ void bfs_async(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdge *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							bool *finished,
							bool *label1,
							bool *label2);

__global__ void sssp_async(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdgeWeighted *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							bool *finished,
							bool *label1,
							bool *label2);

__global__ void sswp_async(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdgeWeighted *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							bool *finished,
							bool *label1,
							bool *label2);

__global__ void cc_async(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdge *edgeList,
							uint64_t *outDegree,
							unsigned int *dist,
							bool *finished,
							bool *label1,
							bool *label2);

__global__ void pr_async(unsigned int numNodes,
							unsigned int from,
							unsigned int numPartitionedEdges,
							uint64_t *activeNodes,
							uint64_t *activeNodesPointer,
							OutEdge *edgeList,
							uint64_t *outDegree,
							float *dist,
							float *delta,
							bool *finished,
							float acc);

__global__ void clearLabel(uint64_t * activeNodes, bool *label, unsigned int size, unsigned int from);

__global__ void mixLabels(uint64_t * activeNodes, bool *label1, bool *label2, unsigned int size, unsigned int from);

__global__ void moveUpLabels(uint64_t * activeNodes, bool *label1, bool *label2, unsigned int size, unsigned int from);



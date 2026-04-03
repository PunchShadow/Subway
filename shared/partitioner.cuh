#ifndef PARTITIONER_CUH
#define PARTITIONER_CUH


#include "globals.hpp"
#include "subgraph.cuh"

template <class E>
class Partitioner
{
private:

public:
	uint numPartitions;
	vector<uint64_t> fromNode;
	vector<uint64_t> fromEdge;
	vector<uint64_t> partitionNodeSize;
	vector<uint64_t> partitionEdgeSize;
	Partitioner();
    void partition(Subgraph<E> &subgraph, uint64_t numActiveNodes);
    void reset();
};

#endif	//	PARTITIONER_CUH




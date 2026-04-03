#ifndef SUBGRAPH_HPP
#define SUBGRAPH_HPP


#include "globals.hpp"


template <class E>
class Subgraph
{
private:

public:
	uint64_t num_nodes;
	uint64_t num_edges;
	uint64_t numActiveNodes;

	uint64_t *activeNodes;
	uint64_t *activeNodesPointer;
	E *activeEdgeList;

	uint64_t *d_activeNodes;
	uint64_t *d_activeNodesPointer;
	E *d_activeEdgeList;

	ull max_partition_size;

	Subgraph(uint64_t num_nodes, uint64_t num_edges);
};

#endif	//	SUBGRAPH_HPP




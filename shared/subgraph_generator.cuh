#ifndef SUBGRAPH_GENERATOR_HPP
#define SUBGRAPH_GENERATOR_HPP


#include "globals.hpp"
#include "graph.cuh"
#include "subgraph.cuh"
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thread>

template <class E>
class SubgraphGenerator
{
private:

public:
	uint64_t *activeNodesLabeling;
	uint64_t *activeNodesDegree;
	uint64_t *prefixLabeling;
	uint64_t *prefixSumDegrees;
	uint64_t *d_activeNodesLabeling;
	uint64_t *d_activeNodesDegree;
	uint64_t *d_prefixLabeling;
	uint64_t *d_prefixSumDegrees;
	SubgraphGenerator(Graph<E> &graph);
	SubgraphGenerator(GraphPR<E> &graph);
	void generate(Graph<E> &graph, Subgraph<E> &subgraph);
	void generate(GraphPR<E> &graph, Subgraph<E> &subgraph, float acc);
};

#endif	//	SUBGRAPH_GENERATOR_HPP




#include "graph.cuh"
#include "gpu_error_check.cuh"
#include <cctype>
#include <limits>

static bool IsCommentOrEmptyLine(const string& line)
{
	for(size_t i = 0; i < line.size(); i++)
	{
		unsigned char c = static_cast<unsigned char>(line[i]);
		if(!isspace(c))
			return c == '#' || c == '%';
	}
	return true;
}

static bool IsBinaryGraphFormat(const string& format)
{
	return format == "bcsr" || format == "bwcsr" ||
		   format == "bcsr64" || format == "bwcsr64";
}

static bool BinaryGraphHasWeight(const string& format)
{
	return format == "bwcsr" || format == "bwcsr64";
}

static bool BinaryGraphUses64Bit(const string& format)
{
	return format == "bcsr64" || format == "bwcsr64";
}

template <typename T>
static void ReadBinaryVector(ifstream& infile, vector<T>& values, const string& field)
{
	if(values.empty())
		return;

	infile.read(reinterpret_cast<char*>(values.data()), sizeof(T) * values.size());
	if(!infile)
	{
		cerr << "Failed to read " << field << " from the binary graph file.\n";
		exit(-1);
	}
}

template <typename GraphType, typename E>
static void ReadBinaryGraphFile(GraphType& graph)
{
	ifstream infile(graph.graphFilePath, ios::in | ios::binary);
	if(!infile)
	{
		cerr << "Failed to open graph file: " << graph.graphFilePath << endl;
		exit(-1);
	}

	bool fileHasWeight = BinaryGraphHasWeight(graph.graphFormat);
	bool use64BitBinary = BinaryGraphUses64Bit(graph.graphFormat);

	if(use64BitBinary)
	{
		infile.read(reinterpret_cast<char*>(&graph.num_nodes), sizeof(uint64_t));
		infile.read(reinterpret_cast<char*>(&graph.num_edges), sizeof(uint64_t));
	}
	else
	{
		uint32_t tmp_num_nodes = 0;
		uint32_t tmp_num_edges = 0;
		infile.read(reinterpret_cast<char*>(&tmp_num_nodes), sizeof(uint32_t));
		infile.read(reinterpret_cast<char*>(&tmp_num_edges), sizeof(uint32_t));
		graph.num_nodes = tmp_num_nodes;
		graph.num_edges = tmp_num_edges;
	}

	if(!infile)
	{
		cerr << "Failed to read graph header from " << graph.graphFilePath << endl;
		exit(-1);
	}

	graph.nodePointer = new uint64_t[graph.num_nodes + 1];
	gpuErrorcheck(cudaMallocHost(&graph.edgeList, (graph.num_edges) * sizeof(E)));

	if(use64BitBinary)
	{
		vector<uint64_t> tmp_nodePointer(graph.num_nodes);
		ReadBinaryVector(infile, tmp_nodePointer, "node pointers");
		for(uint64_t i = 0; i < graph.num_nodes; i++)
			graph.nodePointer[i] = tmp_nodePointer[i];
		graph.nodePointer[graph.num_nodes] = graph.num_edges;

		if(fileHasWeight)
		{
			struct OutEdgeWeighted64 { uint64_t end; uint64_t w8; };
			vector<OutEdgeWeighted64> weightedEdgeList(graph.num_edges);
			ReadBinaryVector(infile, weightedEdgeList, "weighted edges");
			for(uint64_t i = 0; i < graph.num_edges; i++)
			{
				graph.edgeList[i].end = weightedEdgeList[i].end;
				graph.AssignW8(weightedEdgeList[i].w8, i);
			}
		}
		else
		{
			vector<uint64_t> plainEdgeList(graph.num_edges);
			ReadBinaryVector(infile, plainEdgeList, "edges");
			for(uint64_t i = 0; i < graph.num_edges; i++)
			{
				graph.edgeList[i].end = plainEdgeList[i];
				graph.AssignW8(1, i);
			}
		}
	}
	else
	{
		vector<uint32_t> tmp_nodePointer(graph.num_nodes);
		ReadBinaryVector(infile, tmp_nodePointer, "node pointers");
		for(uint64_t i = 0; i < graph.num_nodes; i++)
			graph.nodePointer[i] = tmp_nodePointer[i];
		graph.nodePointer[graph.num_nodes] = graph.num_edges;

		if(fileHasWeight)
		{
			struct OutEdgeWeighted32 { uint32_t end; uint32_t w8; };
			vector<OutEdgeWeighted32> weightedEdgeList(graph.num_edges);
			ReadBinaryVector(infile, weightedEdgeList, "weighted edges");
			for(uint64_t i = 0; i < graph.num_edges; i++)
			{
				graph.edgeList[i].end = weightedEdgeList[i].end;
				graph.AssignW8(weightedEdgeList[i].w8, i);
			}
		}
		else
		{
			vector<uint32_t> plainEdgeList(graph.num_edges);
			ReadBinaryVector(infile, plainEdgeList, "edges");
			for(uint64_t i = 0; i < graph.num_edges; i++)
			{
				graph.edgeList[i].end = plainEdgeList[i];
				graph.AssignW8(1, i);
			}
		}
	}
}

template <class E>
Graph<E>::Graph(string graphFilePath, bool isWeighted)
{
	this->graphFilePath = graphFilePath;
	this->isWeighted = isWeighted;
}

template <class E>
string Graph<E>::GetFileExtension(string fileName)
{
    if(fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".")+1);
    return "";
}

template <>
void Graph<OutEdgeWeighted>::AssignW8(uint64_t w8, uint64_t index)
{
	if(w8 > static_cast<uint64_t>(std::numeric_limits<uint>::max()))
	{
		cerr << "Edge weight " << w8 << " exceeds Subway's in-memory unsigned int weight type.\n";
		exit(-1);
	}
    edgeList[index].w8 = static_cast<uint>(w8);
}

template <>
void Graph<OutEdge>::AssignW8(uint64_t w8, uint64_t index)
{
	(void)w8;
	(void)index;
}

template <class E>
void Graph<E>::ReadGraph()
{

	cout << "Reading the input graph from the following file:\n>> " << graphFilePath << endl;
	
	this->graphFormat = GetFileExtension(graphFilePath);
	
	if(IsBinaryGraphFormat(graphFormat))
	{
		ReadBinaryGraphFile<Graph<E>, E>(*this);
	}
	else if(graphFormat == "el" || graphFormat == "wel" ||
		graphFormat == "txt" || graphFormat == "snap")
	{
		ifstream infile;
		infile.open(graphFilePath);
		stringstream ss;
		uint64_t max = 0;
		string line;
		uint64_t edgeCounter = 0;
		if(isWeighted)
		{
			vector<EdgeWeighted> edges;
			EdgeWeighted newEdge;
			while(getline( infile, line ))
			{
				if(IsCommentOrEmptyLine(line))
					continue;

				ss.str("");
				ss.clear();
				ss << line;

				if(!(ss >> newEdge.source >> newEdge.end))
					continue;
				if(!(ss >> newEdge.w8))
					newEdge.w8 = 1;

				edges.push_back(newEdge);
				edgeCounter++;

				if(max < newEdge.source)
					max = newEdge.source;
				if(max < newEdge.end)
					max = newEdge.end;
			}
			infile.close();
			num_nodes = max + 1;
			num_edges = edgeCounter;
			nodePointer = new uint64_t[num_nodes+1];
			gpuErrorcheck(cudaMallocHost(&edgeList, (num_edges) * sizeof(E)));
			uint64_t *degree = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				degree[i] = 0;
			for(uint64_t i=0; i<num_edges; i++)
				degree[edges[i].source]++;

			uint64_t counter=0;
			for(uint64_t i=0; i<num_nodes; i++)
			{
				nodePointer[i] = counter;
				counter = counter + degree[i];
			}
			nodePointer[num_nodes] = num_edges;
			uint64_t *outDegreeCounter  = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				outDegreeCounter[i] = 0;
			uint64_t location;
			for(uint64_t i=0; i<num_edges; i++)
			{
				location = nodePointer[edges[i].source] + outDegreeCounter[edges[i].source];
				edgeList[location].end = edges[i].end;
				if(isWeighted)
					AssignW8(edges[i].w8, location);
					//edgeList[location].w8 = edges[i].w8;
				outDegreeCounter[edges[i].source]++;
			}
			edges.clear();
			delete[] degree;
			delete[] outDegreeCounter;

		}
		else
		{
			vector<Edge> edges;
			Edge newEdge;
			while(getline( infile, line ))
			{
				if(IsCommentOrEmptyLine(line))
					continue;

				ss.str("");
				ss.clear();
				ss << line;

				if(!(ss >> newEdge.source >> newEdge.end))
					continue;

				edges.push_back(newEdge);
				edgeCounter++;

				if(max < newEdge.source)
					max = newEdge.source;
				if(max < newEdge.end)
					max = newEdge.end;
			}
			infile.close();
			num_nodes = max + 1;
			num_edges = edgeCounter;
			nodePointer = new uint64_t[num_nodes+1];
			gpuErrorcheck(cudaMallocHost(&edgeList, (num_edges) * sizeof(E)));
			uint64_t *degree = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				degree[i] = 0;
			for(uint64_t i=0; i<num_edges; i++)
				degree[edges[i].source]++;

			uint64_t counter=0;
			for(uint64_t i=0; i<num_nodes; i++)
			{
				nodePointer[i] = counter;
				counter = counter + degree[i];
			}
			nodePointer[num_nodes] = num_edges;
			uint64_t *outDegreeCounter  = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				outDegreeCounter[i] = 0;
			uint64_t location;
			for(uint64_t i=0; i<num_edges; i++)
			{
				location = nodePointer[edges[i].source] + outDegreeCounter[edges[i].source];
				edgeList[location].end = edges[i].end;
				//if(isWeighted)
				//	edgeList[location].w8 = edges[i].w8;
				outDegreeCounter[edges[i].source]++;
			}
			edges.clear();
			delete[] degree;
			delete[] outDegreeCounter;
		}
	}
	else
	{
		cout << "The graph format is not supported!\n";
		exit(-1);
	}

	outDegree  = new uint64_t[num_nodes];

	for(uint64_t i=1; i<num_nodes-1; i++)
		outDegree[i-1] = nodePointer[i] - nodePointer[i-1];
	outDegree[num_nodes-1] = num_edges - nodePointer[num_nodes-1];

	label1 = new bool[num_nodes];
	label2 = new bool[num_nodes];
	value  = new unsigned int[num_nodes];

	gpuErrorcheck(cudaMalloc(&d_outDegree, num_nodes * sizeof(uint64_t)));
	gpuErrorcheck(cudaMalloc(&d_value, num_nodes * sizeof(unsigned int)));
	gpuErrorcheck(cudaMalloc(&d_label1, num_nodes * sizeof(bool)));
	gpuErrorcheck(cudaMalloc(&d_label2, num_nodes * sizeof(bool)));

	cout << "Done reading.\n";
	cout << "Number of nodes = " << num_nodes << endl;
	cout << "Number of edges = " << num_edges << endl;


}

//--------------------------------------

template <class E>
GraphPR<E>::GraphPR(string graphFilePath, bool isWeighted)
{
	this->graphFilePath = graphFilePath;
	this->isWeighted = isWeighted;
}

template <class E>
string GraphPR<E>::GetFileExtension(string fileName)
{
    if(fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".")+1);
    return "";
}

template <>
void GraphPR<OutEdgeWeighted>::AssignW8(uint64_t w8, uint64_t index)
{
	if(w8 > static_cast<uint64_t>(std::numeric_limits<uint>::max()))
	{
		cerr << "Edge weight " << w8 << " exceeds Subway's in-memory unsigned int weight type.\n";
		exit(-1);
	}
    edgeList[index].w8 = static_cast<uint>(w8);
}

template <>
void GraphPR<OutEdge>::AssignW8(uint64_t w8, uint64_t index)
{
	(void)w8;
	(void)index;
}

template <class E>
void GraphPR<E>::ReadGraph()
{

	cout << "Reading the input graph from the following file:\n>> " << graphFilePath << endl;
	
	this->graphFormat = GetFileExtension(graphFilePath);
	
	if(IsBinaryGraphFormat(graphFormat))
	{
		ReadBinaryGraphFile<GraphPR<E>, E>(*this);
	}
	else if(graphFormat == "el" || graphFormat == "wel" ||
		graphFormat == "txt" || graphFormat == "snap")
	{
		ifstream infile;
		infile.open(graphFilePath);
		stringstream ss;
		uint64_t max = 0;
		string line;
		uint64_t edgeCounter = 0;
		if(isWeighted)
		{
			vector<EdgeWeighted> edges;
			EdgeWeighted newEdge;
			while(getline( infile, line ))
			{
				if(IsCommentOrEmptyLine(line))
					continue;

				ss.str("");
				ss.clear();
				ss << line;

				if(!(ss >> newEdge.source >> newEdge.end))
					continue;
				if(!(ss >> newEdge.w8))
					newEdge.w8 = 1;

				edges.push_back(newEdge);
				edgeCounter++;

				if(max < newEdge.source)
					max = newEdge.source;
				if(max < newEdge.end)
					max = newEdge.end;
			}
			infile.close();
			num_nodes = max + 1;
			num_edges = edgeCounter;
			nodePointer = new uint64_t[num_nodes+1];
			gpuErrorcheck(cudaMallocHost(&edgeList, (num_edges) * sizeof(E)));
			uint64_t *degree = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				degree[i] = 0;
			for(uint64_t i=0; i<num_edges; i++)
				degree[edges[i].source]++;

			uint64_t counter=0;
			for(uint64_t i=0; i<num_nodes; i++)
			{
				nodePointer[i] = counter;
				counter = counter + degree[i];
			}
			nodePointer[num_nodes] = num_edges;
			uint64_t *outDegreeCounter  = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				outDegreeCounter[i] = 0;
			uint64_t location;
			for(uint64_t i=0; i<num_edges; i++)
			{
				location = nodePointer[edges[i].source] + outDegreeCounter[edges[i].source];
				edgeList[location].end = edges[i].end;
				if(isWeighted)
					AssignW8(edges[i].w8, location);
					//edgeList[location].w8 = edges[i].w8;
				outDegreeCounter[edges[i].source]++;
			}
			edges.clear();
			delete[] degree;
			delete[] outDegreeCounter;

		}
		else
		{
			vector<Edge> edges;
			Edge newEdge;
			while(getline( infile, line ))
			{
				if(IsCommentOrEmptyLine(line))
					continue;

				ss.str("");
				ss.clear();
				ss << line;

				if(!(ss >> newEdge.source >> newEdge.end))
					continue;

				edges.push_back(newEdge);
				edgeCounter++;

				if(max < newEdge.source)
					max = newEdge.source;
				if(max < newEdge.end)
					max = newEdge.end;
			}
			infile.close();
			num_nodes = max + 1;
			num_edges = edgeCounter;
			nodePointer = new uint64_t[num_nodes+1];
			gpuErrorcheck(cudaMallocHost(&edgeList, (num_edges) * sizeof(E)));
			uint64_t *degree = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				degree[i] = 0;
			for(uint64_t i=0; i<num_edges; i++)
				degree[edges[i].source]++;

			uint64_t counter=0;
			for(uint64_t i=0; i<num_nodes; i++)
			{
				nodePointer[i] = counter;
				counter = counter + degree[i];
			}
			nodePointer[num_nodes] = num_edges;
			uint64_t *outDegreeCounter  = new uint64_t[num_nodes];
			for(uint64_t i=0; i<num_nodes; i++)
				outDegreeCounter[i] = 0;
			uint64_t location;
			for(uint64_t i=0; i<num_edges; i++)
			{
				location = nodePointer[edges[i].source] + outDegreeCounter[edges[i].source];
				edgeList[location].end = edges[i].end;
				//if(isWeighted)
				//	edgeList[location].w8 = edges[i].w8;
				outDegreeCounter[edges[i].source]++;
			}
			edges.clear();
			delete[] degree;
			delete[] outDegreeCounter;
		}
	}
	else
	{
		cout << "The graph format is not supported!\n";
		exit(-1);
	}

	outDegree  = new uint64_t[num_nodes];

	for(uint64_t i=1; i<num_nodes-1; i++)
		outDegree[i-1] = nodePointer[i] - nodePointer[i-1];
	outDegree[num_nodes-1] = num_edges - nodePointer[num_nodes-1];


	value  = new float[num_nodes];
	delta  = new float[num_nodes];

	gpuErrorcheck(cudaMalloc(&d_outDegree, num_nodes * sizeof(uint64_t)));
	gpuErrorcheck(cudaMalloc(&d_value, num_nodes * sizeof(float)));
	gpuErrorcheck(cudaMalloc(&d_delta, num_nodes * sizeof(float)));


	cout << "Done reading.\n";
	cout << "Number of nodes = " << num_nodes << endl;
	cout << "Number of edges = " << num_edges << endl;


}


template class Graph<OutEdge>;
template class Graph<OutEdgeWeighted>;

template class GraphPR<OutEdge>;
template class GraphPR<OutEdgeWeighted>;

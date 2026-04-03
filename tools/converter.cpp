#include "../shared/globals.hpp"
#include <cctype>
#include <limits>

enum class OutputFormat
{
	FORMAT_32,
	FORMAT_64
};

struct ParsedEdge
{
	uint64_t source;
	uint64_t end;
	uint64_t w8;
};

struct BinaryOutEdge32
{
	uint32_t end;
};

struct BinaryOutEdgeWeighted32
{
	uint32_t end;
	uint32_t w8;
};

struct BinaryOutEdge64
{
	uint64_t end;
};

struct BinaryOutEdgeWeighted64
{
	uint64_t end;
	uint64_t w8;
};

string GetFileExtension(string fileName)
{
    if(fileName.find_last_of(".") != string::npos)
        return fileName.substr(fileName.find_last_of(".")+1);
    return "";
}

string ReplaceExtension(string fileName, string extension)
{
	size_t dot = fileName.find_last_of(".");
	if(dot == string::npos)
		return fileName + "." + extension;
	return fileName.substr(0, dot + 1) + extension;
}

bool IsCommentOrEmptyLine(const string& line)
{
	for(size_t i = 0; i < line.size(); i++)
	{
		unsigned char c = static_cast<unsigned char>(line[i]);
		if(!isspace(c))
			return c == '#' || c == '%';
	}
	return true;
}

void PrintUsage(const char* program)
{
	cout << "Usage: " << program << " <input_graph> [--format 32|64]\n";
	cout << "       " << program << " <input_graph> [32|64]\n\n";
	cout << "Supported inputs: .el, .txt, .snap, .wel\n";
	cout << "32-bit output extensions: .bcsr / .bwcsr\n";
	cout << "64-bit output extensions: .bcsr64 / .bwcsr64\n";
}

[[noreturn]] void ExitWithError(const string& message)
{
	cerr << message << endl;
	exit(EXIT_FAILURE);
}

OutputFormat ParseOutputFormat(int argc, char** argv)
{
	if(argc == 2)
		return OutputFormat::FORMAT_32;

	if(argc == 3)
	{
		string format = argv[2];
		if(format == "32")
			return OutputFormat::FORMAT_32;
		if(format == "64")
			return OutputFormat::FORMAT_64;
		if(format == "--help" || format == "-h")
		{
			PrintUsage(argv[0]);
			exit(EXIT_SUCCESS);
		}
	}

	if(argc == 4)
	{
		string flag = argv[2];
		string value = argv[3];
		if((flag == "--format" || flag == "-f") && value == "32")
			return OutputFormat::FORMAT_32;
		if((flag == "--format" || flag == "-f") && value == "64")
			return OutputFormat::FORMAT_64;
	}

	PrintUsage(argv[0]);
	exit(EXIT_FAILURE);
}

template <typename T>
T CheckedCast(uint64_t value, const string& fieldName)
{
	if(value > static_cast<uint64_t>(std::numeric_limits<T>::max()))
		ExitWithError("Value " + to_string(value) + " for " + fieldName + " exceeds the selected output format.");
	return static_cast<T>(value);
}

string GetOutputExtension(bool hasWeight, OutputFormat outputFormat)
{
	if(outputFormat == OutputFormat::FORMAT_64)
		return hasWeight ? "bwcsr64" : "bcsr64";
	return hasWeight ? "bwcsr" : "bcsr";
}

template <typename T>
void WriteScalar(std::ofstream& outfile, T value)
{
	outfile.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void WriteBuffer(std::ofstream& outfile, const vector<T>& values)
{
	if(!values.empty())
		outfile.write(reinterpret_cast<const char*>(values.data()), sizeof(T) * values.size());
}

void BuildCsr(const vector<ParsedEdge>& edges,
				uint64_t num_nodes,
				vector<uint64_t>& nodePointer,
				vector<uint64_t>& edgeLocation)
{
	vector<uint64_t> degree(num_nodes, 0);
	for(uint64_t i = 0; i < edges.size(); i++)
		degree[edges[i].source]++;

	nodePointer.assign(num_nodes + 1, 0);
	uint64_t counter = 0;
	for(uint64_t i = 0; i < num_nodes; i++)
	{
		nodePointer[i] = counter;
		counter += degree[i];
	}
	nodePointer[num_nodes] = counter;

	edgeLocation.assign(num_nodes, 0);
}

void WriteBinaryGraph(const string& input,
						const vector<ParsedEdge>& edges,
						bool hasWeight,
						OutputFormat outputFormat)
{
	uint64_t maxNode = 0;
	for(uint64_t i = 0; i < edges.size(); i++)
	{
		if(maxNode < edges[i].source)
			maxNode = edges[i].source;
		if(maxNode < edges[i].end)
			maxNode = edges[i].end;
	}

	uint64_t num_nodes = edges.empty() ? 0 : maxNode + 1;
	uint64_t num_edges = edges.size();
	vector<uint64_t> nodePointer;
	vector<uint64_t> edgeLocation;
	BuildCsr(edges, num_nodes, nodePointer, edgeLocation);

	std::ofstream outfile(ReplaceExtension(input, GetOutputExtension(hasWeight, outputFormat)), std::ofstream::binary);
	if(!outfile)
		ExitWithError("Failed to open output file for writing.");

	if(outputFormat == OutputFormat::FORMAT_64)
	{
		WriteScalar(outfile, num_nodes);
		WriteScalar(outfile, num_edges);

		vector<uint64_t> serializedNodePointer(num_nodes);
		for(uint64_t i = 0; i < num_nodes; i++)
			serializedNodePointer[i] = nodePointer[i];
		WriteBuffer(outfile, serializedNodePointer);

		if(hasWeight)
		{
			vector<BinaryOutEdgeWeighted64> edgeList(num_edges);
			for(uint64_t i = 0; i < num_edges; i++)
			{
				uint64_t location = nodePointer[edges[i].source] + edgeLocation[edges[i].source];
				edgeList[location].end = edges[i].end;
				edgeList[location].w8 = edges[i].w8;
				edgeLocation[edges[i].source]++;
			}
			WriteBuffer(outfile, edgeList);
		}
		else
		{
			vector<BinaryOutEdge64> edgeList(num_edges);
			for(uint64_t i = 0; i < num_edges; i++)
			{
				uint64_t location = nodePointer[edges[i].source] + edgeLocation[edges[i].source];
				edgeList[location].end = edges[i].end;
				edgeLocation[edges[i].source]++;
			}
			WriteBuffer(outfile, edgeList);
		}
	}
	else
	{
		uint32_t serializedNumNodes = CheckedCast<uint32_t>(num_nodes, "num_nodes");
		uint32_t serializedNumEdges = CheckedCast<uint32_t>(num_edges, "num_edges");
		WriteScalar(outfile, serializedNumNodes);
		WriteScalar(outfile, serializedNumEdges);

		vector<uint32_t> serializedNodePointer(num_nodes);
		for(uint64_t i = 0; i < num_nodes; i++)
			serializedNodePointer[i] = CheckedCast<uint32_t>(nodePointer[i], "nodePointer");
		WriteBuffer(outfile, serializedNodePointer);

		if(hasWeight)
		{
			vector<BinaryOutEdgeWeighted32> edgeList(num_edges);
			for(uint64_t i = 0; i < num_edges; i++)
			{
				uint64_t location = nodePointer[edges[i].source] + edgeLocation[edges[i].source];
				edgeList[location].end = CheckedCast<uint32_t>(edges[i].end, "edge destination");
				edgeList[location].w8 = CheckedCast<uint32_t>(edges[i].w8, "edge weight");
				edgeLocation[edges[i].source]++;
			}
			WriteBuffer(outfile, edgeList);
		}
		else
		{
			vector<BinaryOutEdge32> edgeList(num_edges);
			for(uint64_t i = 0; i < num_edges; i++)
			{
				uint64_t location = nodePointer[edges[i].source] + edgeLocation[edges[i].source];
				edgeList[location].end = CheckedCast<uint32_t>(edges[i].end, "edge destination");
				edgeLocation[edges[i].source]++;
			}
			WriteBuffer(outfile, edgeList);
		}
	}

	if(!outfile)
		ExitWithError("Failed while writing the output file.");
}

int main(int argc, char** argv)
{
	if(argc == 2 && (string(argv[1]) == "--help" || string(argv[1]) == "-h"))
	{
		PrintUsage(argv[0]);
		return 0;
	}

	if(argc < 2 || argc > 4)
	{
		PrintUsage(argv[0]);
		return EXIT_FAILURE;
	}
	
	string input = string(argv[1]);
	OutputFormat outputFormat = ParseOutputFormat(argc, argv);
	
	if(GetFileExtension(input) == "el" ||
		GetFileExtension(input) == "txt" ||
		GetFileExtension(input) == "snap")
	{
		ifstream infile;
		infile.open(input);
		stringstream ss;
		string line;
		
		bool hasWeight = false;
		vector<ParsedEdge> edges;
		ParsedEdge newEdge;
		while(getline( infile, line ))
		{
			if(IsCommentOrEmptyLine(line))
				continue;

			ss.str("");
			ss.clear();
			ss << line;

			if(!(ss >> newEdge.source >> newEdge.end))
				continue;
			if(ss >> newEdge.w8)
				hasWeight = true;
			else
				newEdge.w8 = 1;
			
			edges.push_back(newEdge);
		}			
		infile.close();

		WriteBinaryGraph(input, edges, hasWeight, outputFormat);
	}
	else if(GetFileExtension(input) == "wel")
	{
		ifstream infile;
		infile.open(input);
		stringstream ss;
		string line;
		
		vector<ParsedEdge> edges;
		ParsedEdge newEdge;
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
		}			
		infile.close();

		WriteBinaryGraph(input, edges, true, outputFormat);
	}
	else
	{
		ExitWithError("Input file format is not supported.");
	}

}

#ifndef GLOBALS_HPP
#define GLOBALS_HPP

#include <iostream>
#include <stdlib.h>
#include <ctime>
#include <fstream>
#include <string>
#include <ctime>
#include <random>
#include <stdio.h>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <cstring>
#include <vector>
#include <cstdlib>
#include <math.h>
#include <chrono>
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <cstdint>

using namespace std;

const unsigned int DIST_INFINITY = std::numeric_limits<unsigned int>::max() - 1;

typedef unsigned int uint;
typedef unsigned long long ull;


struct OutEdge{
    uint64_t end;
};

struct OutEdgeWeighted{
    uint64_t end;
    uint w8;
};

struct Edge{
	uint64_t source;
    uint64_t end;
};

struct EdgeWeighted{
	uint64_t source;
    uint64_t end;
    uint w8;
};




#endif 	//	GLOBALS_HPP

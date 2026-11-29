all: link

link: compile
	@echo "Linking files"
	g++ -o bin/server bin/Main.o bin/Model.o bin/Server.o bin/GPU.o bin/MemoryBlock.o bin/Request.o bin/GenerativeRequest.o bin/EmbeddingRequest.o bin/SchedulingPolicy.o

compile: src/Main.cpp src/Model.cpp src/Server.cpp src/GPU.cpp src/MemoryBlock.cpp src/Request.cpp src/GenerativeRequest.cpp src/EmbeddingRequest.cpp src/SchedulingPolicy.cpp
	@echo "Compiling source code"
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/Main.cpp -o bin/Main.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/Model.cpp -o bin/Model.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/Server.cpp -o bin/Server.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/GPU.cpp -o bin/GPU.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/MemoryBlock.cpp -o bin/MemoryBlock.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/Request.cpp -o bin/Request.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/GenerativeRequest.cpp -o bin/GenerativeRequest.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/EmbeddingRequest.cpp -o bin/EmbeddingRequest.o
	g++ -g -Wall -Weffc++ -std=c++11 -c -Iinclude src/SchedulingPolicy.cpp -o bin/SchedulingPolicy.o

clean:
	@echo "Cleaning bin directory"
	rm -rf bin/*

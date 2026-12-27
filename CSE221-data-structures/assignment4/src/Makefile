CXX := clang++
CPPFLAGS := -I.
CXXFLAGS := -std=c++17 -Wall -Wextra -MMD -MP

SRC_DIR := .
BUILD_DIR := build
TARGET := $(BUILD_DIR)/main
SOURCES := student_map.cpp student_ordered_map.cpp student_database.cpp main.cpp
OBJECTS := $(SOURCES:%.cpp=$(BUILD_DIR)/%.o)
DEPS := $(OBJECTS:.o=.d)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

clean:
	rm -rf $(BUILD_DIR)

-include $(DEPS)

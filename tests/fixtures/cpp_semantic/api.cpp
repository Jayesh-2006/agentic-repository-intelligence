#include "api.h"
namespace demo {
int add(int value) { return value + 1; }
double add(double value) { return value + 0.5; }
Worker::Worker() {}
int Worker::run() { return add(3); }
int Worker::step() { return add(4); }
}

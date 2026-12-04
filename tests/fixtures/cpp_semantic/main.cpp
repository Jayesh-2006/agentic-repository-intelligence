#include "api.h"
int main() {
    auto* worker = new demo::Worker();
    int a = demo::add(1); double b = demo::add(1.5);
    return worker->run() + demo::Worker::step() + a + (int)b;
}

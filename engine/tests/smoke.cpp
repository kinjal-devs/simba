#include "simba/simba.hpp"

int main() {
    return simba::version() == "0.1.0" ? 0 : 1;
}

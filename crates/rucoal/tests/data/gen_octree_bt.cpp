// Writes octree.bt: an occupancy octree in the binary file format, written by the octomap
// library the reference links against, to check that rucoal reads and writes the same bytes.
// Run once in the dev container (g++ is in the image):
//   ./dev.sh bash -c 'P=$(python -c "import cmeel; print(cmeel.__path__[0])").prefix &&
//     g++ -O0 -std=c++17 crates/rucoal/tests/data/gen_octree_bt.cpp -I$P/include
//       -L$P/lib -loctomap -loctomath -Wl,-rpath,$P/lib -o /tmp/gen_octree_bt &&
//     /tmp/gen_octree_bt crates/rucoal/tests/data/octree.bt'
// The points are dyadic rationals, so rucoal rebuilds the same tree from the same updates.
#include <octomap/OcTree.h>

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  octomap::OcTree tree(0.05);
  for (int i = 0; i < 200; ++i) {
    double x = ((i * 37) % 64) / 64.0 - 0.5;
    double y = ((i * 11) % 32) / 32.0 - 0.5;
    double z = ((i * 5) % 16) / 16.0 - 0.5;
    // Every fourth update marks free space; a few repeat, so log-odds accumulate.
    tree.updateNode(x, y, z, i % 4 != 0, i % 3 != 0);
  }
  tree.updateInnerOccupancy();
  return tree.writeBinary(argv[1]) ? 0 : 1;
}

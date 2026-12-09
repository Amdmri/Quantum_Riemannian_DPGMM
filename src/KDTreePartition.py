import torch
from Helper import Helper
from sklearn.datasets import load_iris

class KDTreePartitioner:
    def __init__(self, depth, helper: "Helper", device="cpu", dtype=torch.float64):
        self.depth = depth
        self.helper = helper  # 🔥 reuse Helper
        self.device = torch.device(device)
        self.dtype = dtype

    # --------------------------------------------------
    # Main entry(equivalent to init_kdtree_partitions)
    # --------------------------------------------------
    def init_kdtree_partitions(self, given_data):
        D, N = given_data.shape
        indices = torch.arange(N)

        root = self.mk_kdtree_partition(given_data, indices)
        partitions = self.expand_recursively(root, self.depth)

        return partitions

    # --------------------------------------------------
    # Recursive expansion
    # --------------------------------------------------
    def expand_recursively(self, partition, depth):
        children = self.mk_children_of_partition(partition)

        if depth == 1 or len(children) == 1:
            return children
        else:
            p1 = self.expand_recursively(children[0], depth - 1)
            p2 = self.expand_recursively(children[1], depth - 1)
            return p1 + p2

    # --------------------------------------------------
    # Split partition into children
    # --------------------------------------------------
    def mk_children_of_partition(self, partition):
        if partition["N"] == 1:
            return [partition]

        data = partition["given_data"][:, partition["indices"]]

        direction = self.helper.divide_by_principal_component(
            data,
            partition["sigma"],
            partition["mean"]
        )

        positive_I = torch.where(direction >= 0)[0]
        negative_I = torch.where(direction < 0)[0]

        if len(positive_I) == 0 or len(negative_I) == 0:
            return [partition]

        child1 = self.mk_kdtree_partition(
            partition["given_data"],
            partition["indices"][positive_I]
        )
        child2 = self.mk_kdtree_partition(
            partition["given_data"],
            partition["indices"][negative_I]
        )

        return [child1, child2]

    # --------------------------------------------------
    # Partition construction (and sufficient statistics of partitions)
    # --------------------------------------------------
    def mk_kdtree_partition(self, given_data, indices):
        N = len(indices)

        if N == 0:
            raise ValueError("indices must have at least one index.")

        data_a = given_data[:, indices]

        sum_x = torch.sum(data_a, dim=1)
        mean = sum_x / N

        sum_xx = data_a @ data_a.T
        sigma = sum_xx / N - torch.outer(mean, mean)

        return {
            "N": N,
            "given_data": given_data,
            "indices": indices,
            "sum_x": sum_x,
            "mean": mean,
            "sum_xx": sum_xx,
            "sigma": sigma,
            "children": []
        }
# -----------------------------------------------------------------------------------


# ----------------------------------------------------------
# Example usage / sanity check
# ----------------------------------------------------------

# if __name__ == "__main__":

#     torch.manual_seed(0)

#     # create helper instance
#     helper = Helper(device="cpu", dtype=torch.float64)

#     # Generate synthetic data
#     D, N = 5, 150
#     data = torch.randn(D, N, dtype=torch.float64)
    
#     # --------------------------------------------------
#     # Load Iris dataset
#     # --------------------------------------------------
#     # iris = load_iris()

#     # X = iris.data  # shape: (N, D) = (150, 4)

#     # Convert to torch and transpose to (D, N)
#     # data = torch.tensor(X, dtype=torch.float64).T

#     D, N = data.shape

#     print(f"\nLoaded Iris dataset with shape: D={D}, N={N}")

#     # Build KD-tree
#     kd = KDTreePartitioner(depth=4, helper=helper)
#     partitions = kd.init_kdtree_partitions(data)

#     print(f"\nNumber of partitions: {len(partitions)}")
#     print("Partition keys:", partitions[0].keys())

#     # 🔹 Print indices and mean of each partition
#     for i, p in enumerate(partitions):
#         print(f"\nPartition {i}:")
#         print("Size:", p["N"])
#         print("Indices:", p["indices"].tolist())
#         print("Mean:", p["mean"].detach().cpu().numpy())

#     # --------------------------------------------------
#     # Test mk_non_kdtree_q_of_z
#     # --------------------------------------------------

#     A = len(partitions)   # number of partitions
#     K = 4                 # number of clusters

#     # Random partition-level responsibilities
#     q_of_z = torch.rand(A, K)
#     q_of_z = q_of_z / q_of_z.sum(dim=1, keepdim=True)

#     print("\nPartition-level q_of_z (A x K):")
#     print(q_of_z)

#     # Expand to data-point level
#     nonkdtree_q = helper.mk_non_kdtree_q_of_z(data, partitions, q_of_z)

#     print("\nExpanded non-KD-tree q_of_z (N x K):")
#     print(nonkdtree_q)

#     # --------------------------------------------------
#     # Verification for first partition
#     # --------------------------------------------------

#     print("\nVerification for first partition:")

#     first_indices = partitions[0]["indices"]

#     print("Indices:", first_indices.tolist())
#     print("Assigned q(z) for these points:")
#     print(nonkdtree_q[first_indices])

#     print("Original partition q(z):")
#     print(q_of_z[0])
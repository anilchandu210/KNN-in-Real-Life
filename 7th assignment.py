
import numpy as np
from sklearn.neighbors import NearestNeighbors

# Dataset: [Action, Comedy, Horror]
users = np.array([
    [5, 4, 1],  # User A
    [4, 5, 1],  # User B
    [1, 2, 5]   # User C
])

user_names = ["User A", "User B", "User C"]

# New user preferences
new_user = np.array([[5, 4, 1]])

# KNN model
model = NearestNeighbors(n_neighbors=2, metric='euclidean')
model.fit(users)

# Find nearest neighbors
distances, indices = model.kneighbors(new_user)

print("Nearest Users:")
for i in indices[0]:
    print(user_names[i])

print("\nDistances:", distances)
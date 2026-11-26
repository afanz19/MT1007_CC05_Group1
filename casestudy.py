import networkx as nx
from matplotlib import pyplot as plt
import numpy as np

#Declare the nodes name
nodes =["M1","M2","M3","M4","M5","M6","M7","M8","Suspect X","Suspect Y"]

#Mapping labels 1 -> 10 as values to nodes M1 -> Y in a dictionary
labels ={}
for i in range(10):
        labels.setdefault(i+1,nodes[i])

#Create a dictionary which shows the connections in the network
connection = {
              1:[2,4,8,9],
              2:[1,4],
              3:[4,7,8],
              4:[1,2,3,7,10],
              5:[6,8,9,10],
              6:[5,8,10],
              7:[3,4,8,10],
              8:[1,3,5,6,7,9],
              9:[1,5,8],
              10:[4,5,6,7]
              }

#Make a graph G
G = nx.Graph()

#Add nodes to G and relabel G 
G.add_nodes_from(range(1,11))


#Add edges to G
for i in range(1,11):
    for k in connection[i]:
        G.add_edge(i,k)

#Map nodes 1-10 to labels M1, M2..X,Y
G = nx.relabel_nodes(G,labels)

pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos=pos, with_labels=True, node_color="lightblue", edge_color="black",font_size=10,node_size=500)
plt.show()

#Convert graph G into its adjacency matrix A
A = nx.to_numpy_array(G,nodelist=nodes)
print(A)

#Compute A2
A2 = np.dot(A,A)
print(A2)

#Row sum of A2
A2_sum = np.sum(A2,axis=1)
print(A2_sum)

#Make identity matrix I and compute R
I = np.eye(10)
R = I + A + A2
print(R)

#Row sum of R
R_sum = np.sum(R,axis=1)
print(R_sum)

#Row sums of A
A_sum = np.sum(A,axis=1)

#Degree Centrality
deg_cen = A_sum
print(deg_cen)

#Eigenvector Centrality
#Compute Eigenvectors and Eigenvalues
eigvals, eigvecs = np.linalg.eigh(A)     

#Find the position of the largest eigenvalue (index of rho(A))
idx = np.argmax(eigvals)       

#Extract the eigenvector corresponding with the largest eigenvalue (take the column of the eigvecs that belong to that eigenvalue)
eig_vec = np.abs(eigvecs[:, idx]) 

#Normalize the eigenvector centrality
eig_cen = eig_vec / np.linalg.norm(eig_vec)
print(eig_cen)


     










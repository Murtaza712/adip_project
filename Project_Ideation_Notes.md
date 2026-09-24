# ADIP Project Ideation & Pivot Notes

## The Situation
Our instructor criticized the initial project proposal ("RetinaScan") during the literature review phase. The main criticisms were:
1. Need to look into current *groundbreaking* work.
2. The fundus dataset seems old/standard.
3. Using YOLO for classification is not novel ("someone else might have done this").

## Honest Analysis of the Original Proposal
- **Is the problem common?** Yes. Retinal vessel segmentation using classical DIP (Frangi, Top-Hat) was groundbreaking in the early 2000s, but is now a textbook baseline. 
- **The YOLO issue:** Using YOLO or ResNet to classify whole fundus images as "Healthy vs DR" is a very saturated project. Furthermore, YOLO is inherently an object detection model, so using it just for whole-image classification is a bit of a waste of its architecture.
- **The Dataset:** While FIVES is from 2022, 2D Color Fundus Photography is an older modality compared to modern 3D scans (like OCT). However, for a DIP course, 2D fundus is completely appropriate.

## Proposed Pivots for a "Groundbreaking" Project

To ace the literature review and make the project A+ worthy without discarding the DIP fundamentals, we discussed three potential pivots:

### Pivot 1: Foundation Models (The "SAM" Approach)
*   **The Idea:** Marry classical DIP with the absolute cutting edge of 2024 AI: Foundation Models like Meta's Segment Anything Model (SAM) or MedSAM.
*   **How:** Use the classical DIP pipeline (Frangi + Morphological operations) to find rough vessel locations and generate "Prompts" (points or bounding boxes). Feed these prompts into MedSAM to achieve state-of-the-art, zero-shot vessel segmentation.
*   **Why it wins:** It shows a deep understanding of both classical algorithms (used for prompting) and the most modern 2024 AI trends.

### Pivot 2: Explainable AI (XAI) via Lesion Detection & Spatial Mapping
*   **The Idea:** Stop using YOLO as a "black box" classifier. Use it for what it was built for: Object Detection. Connect it physically to the DIP pipeline to create Explainable AI (XAI).
*   **How:** 
    1. Use a lightweight YOLO to draw bounding boxes around specific disease lesions (Microaneurysms, Hemorrhages, Hard Exudates) using a dataset like IDRiD.
    2. Use the classical DIP pipeline to segment the blood vessels.
    3. Write an algorithm to calculate the physical/spatial relationship between the detected lesions and the segmented vascular tree (e.g., "Are hemorrhages occurring near vessel bifurcations?").
*   **Why it wins:** Doctors distrust black boxes. Detecting lesions and mapping them against the vascular tree provides physical, explainable evidence of disease, which is highly sought after in modern medical literature.

### Pivot 3: Topological Graph Neural Networks (GNNs) - (SELECTED)
*   **The Idea:** Move away from standard Convolutional Neural Networks entirely and focus on the pure mathematical topology of the blood vessels.
*   **How:** After skeletonizing the vessels using DIP (Zhang-Suen thinning), convert the vascular network into a Mathematical Graph (Bifurcations = Nodes, Vessels = Edges). Pass this graph into a Graph Neural Network (GNN) to classify the disease based strictly on how twisted or degraded the vein network is.
*   **Why it wins:** GNNs applied to biological vascular networks is a very modern, hot topic. It's a completely unique approach compared to the standard pixel-based classification everyone else does.

## Hardware & Experience Constraints
*   **Constraints:** No strong local GPUs, no budget for cloud compute, and limited prior experience with AI frameworks and research papers.
*   **Conclusion:** Pivot 3 (GNNs) is highly viable for low-compute environments because Graph processing abstract millions of pixels into tiny matrices.

---

## 🧠 Q&A: Deep Dive into Graphs and Disease Classification

### Q: Why shift from direct pixel processing to graph processing? What's the motivation if the problem is already solved?
**A:** The problem of "classification" is solved, but *how* it's solved is heavily criticized by doctors. Standard CNNs (like ResNet or YOLO processing pixels) are "black boxes." They don't explain *why* they made a diagnosis. Sometimes a CNN cheats—it might diagnose an eye as "diseased" simply because the camera lighting was darker, rather than looking at the actual disease! 

**The Motivation is Biological Plausibility:** 
Medical professionals and doctors inherently distrust AI that just stares at pixels. By forcing the AI to look *only* at the mathematical graph of the blood vessels, you guarantee the AI is diagnosing based on actual anatomical structure (the exact same structures doctors look at, like twisted veins and vessel density). You eliminate the possibility of the AI cheating using camera noise or random pixel artifacts. **Doctors trust Graph models far more than CNNs because the logic maps directly to human biology.**

### Q: What is the difference between sending a vein image to YOLO vs. sending it as a Graph to a GNN?
**A:** 
*   **YOLO (CNN) on a vein image:** Even if you feed YOLO a perfect black-and-white image of veins, it just sees a grid of pixels. It runs "sliding windows" over those pixels. It has no structural awareness that "this white line is physically connected to that white line." 
*   **GNN on a graph:** A GNN does not see pixels. It sees a structural network (an adjacency matrix). It explicitly knows that "Vessel A branches into Vessel B and C." It understands connectivity, flow, and topology—which is completely invisible to YOLO.

### Q: Does the Graph method reduce compute power and global warming compared to pure deep learning?
**A:** **Massively.** This is one of the biggest arguments for this project (often referred to as "Green AI"). 
*   **Pure Deep Learning:** A standard fundus image is 1024x1024 pixels (over 1 million pixels). Processing millions of pixels through 50 layers of a CNN requires massive GPU farms, drawing huge amounts of electricity.
*   **The Hybrid Graph Method:** When you use classical DIP to extract the veins and convert them to a graph, you abstract the data. Instead of 1,000,000 pixels, your graph might only have 200 nodes (bifurcations) and 300 edges (vessels). The GNN only has to do math on a 200x200 matrix! You can train a GNN on a standard, low-power CPU in minutes, consuming a fraction of the energy.

### Q: What about papers claiming 99.6% accuracy using CNN+GNN? Doesn't that make our Green AI argument void?
**A:** **No, it makes our argument 100 times stronger.**
The 99.6% accuracy papers typically use a massive CNN to extract features from the image *before* passing them to a GNN. That CNN can take **6 hours** to train on a 16GB RAM machine.
*   **Their Compute:** 6 hours (CNN) + 5 minutes (GNN) = **6 hours and 5 minutes.**
*   **Our Compute:** 0 hours (Classical DIP math requires no training) + 5 minutes (GNN) = **5 minutes.**
By completely eliminating the CNN and replacing it with computationally free Classical DIP, we are reducing the training compute time by **~98%**. 

**The Billion Parameter Logic & Overfitting:**
In medical AI, achieving 99.6% accuracy on a small dataset (~700 images) is almost always a result of **CNN Overfitting**. A modern CNN has hundreds of millions (or even billions) of parameters. When you feed a billion-parameter model only 700 images, it doesn't learn the disease—it literally memorizes the images. It memorizes the camera noise, the lens scratches, and the background lighting. 
By stripping away the CNN and using a GNN (which only has a few thousand parameters), you make it mathematically impossible for the AI to memorize the pixels. The GNN is forced to learn the actual structural logic of the disease. Our pure-graph approach may yield a slightly lower, more realistic accuracy (e.g., 85%-92%), but it is biologically explainable, prevents pixel-level overfitting, and drastically cuts carbon emissions.

### Q: What is a Graph Neural Network (GNN), GCN, and GAT?
*   **GNN (Graph Neural Network):** An AI that learns via "Message Passing." Nodes ask their neighbors for information and update themselves to understand the entire network's structure.
*   **GCN (Graph Convolutional Network):** A type of GNN that is "democratic." A node takes information from all connected neighbors, averages it equally, and updates itself.
*   **GAT (Graph Attention Network):** A smarter type of GNN. It uses "attention" to decide which neighbors are most important. If a node is connected to a huge artery and a tiny capillary, it learns to pay more mathematical attention to the artery when looking for disease signatures.

---

## 🛠️ Implementation Strategy: Image to Graph Conversion
Replacing CNN feature extraction with classical image processing for graph conversion is the core of our "Green AI" hybrid approach.

**Initial Idea (Custom BFS):**
Scanning top-left, finding a white pixel, and running BFS while checking thickness thresholds. 
*Critique:* Good intuition for tracing, but dealing with thickness dynamically during BFS is computationally messy and fails at complex intersections.

**The Classical DIP Pipeline (The Robust Way):**
1. **Skeletonization (Thinning):** Before any BFS, apply Zhang-Suen morphological thinning to the binary image. This reduces every thick vessel to exactly a 1-pixel wide line.
2. **Node Detection:** Scan the 1-pixel skeleton using a 3x3 window.
   - 1 white neighbor = Endpoint (Node)
   - 2 white neighbors = Standard Vessel path (Edge)
   - 3+ white neighbors = Bifurcation (Node)
3. **Edge Tracing (DFS/BFS):** Start at any Node and follow the pixels with exactly 2 neighbors until hitting another Node. This path is your Edge.
4. **Feature Extraction:** 
   - *Length/Tortuosity:* Count the pixels in the traced edge.
   - *Thickness:* Use a Distance Transform on the *original* binary image to map thickness onto the skeletonized edges.

---

## 🤖 AI Implementation: Building and Training the GNN

### Libraries Needed
*   **NetworkX:** Standard Python library to physically construct the graph object from your DIP arrays.
*   **PyTorch Geometric (PyG):** The industry-standard AI library for training Graph Neural Networks.

### Formatting the Data for the GNN
The GNN expects purely mathematical matrices, not images. Your DIP pipeline must output 4 things:
1.  **`x` (Node Features):** 2D Array of node coordinates and angles.
2.  **`edge_index` (Connections):** 2D Array mapping which node is connected to which.
3.  **`edge_attr` (Edge Features):** 2D Array containing the thickness and tortuosity of each edge.
4.  **`y` (Label):** The disease classification (0 for Healthy, 1 for DR, etc.).

### Sample PyTorch Geometric Code
```python
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data

# 1. Package the DIP data into a PyTorch Geometric Graph Object
graph_data = Data(x=x_tensor, edge_index=edge_index_tensor, edge_attr=edge_attr_tensor, y=y_label)

# 2. Define the GNN Model
class RetinalGNN(torch.nn.Module):
    def __init__(self, node_feature_size, num_classes):
        super(RetinalGNN, self).__init__()
        self.conv1 = GCNConv(node_feature_size, 16)
        self.conv2 = GCNConv(16, 32)
        self.classifier = torch.nn.Linear(32, num_classes)

    def forward(self, data):
        nodes, edges, batch = data.x, data.edge_index, data.batch
        
        # Message Passing
        nodes = F.relu(self.conv1(nodes, edges))
        nodes = F.relu(self.conv2(nodes, edges))
        
        # Summarize the graph and classify
        graph_summary = global_mean_pool(nodes, batch)
        return self.classifier(graph_summary)

# 3. Train the Model
model = RetinalGNN(node_feature_size=2, num_classes=2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_function = torch.nn.CrossEntropyLoss()

model.train()
optimizer.zero_grad()                
out = model(graph_data)              
loss = loss_function(out, graph_data.y) 
loss.backward()                      
optimizer.step()                     
```

---

## 📚 Literature Review & Core References
*   **IEEE Reference Paper:** [https://ieeexplore.ieee.org/abstract/document/10976726](https://ieeexplore.ieee.org/abstract/document/10976726)
    *   *Note:* This paper uses a CNN to extract features before using a GNN. Our proposed "Green AI" approach improves upon this by replacing the massive, energy-hungry CNN with classical Digital Image Processing (DIP) to extract the graph features directly.

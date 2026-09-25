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

## Dataset Strategy: Cross-Dataset Validation
To prove our model is truly robust and doesn't just memorize one specific camera lens (a common flaw in CNNs), we must train and test on multiple datasets. This proves "generalization."
*   **FIVES (2022):** You already have this. It is excellent because it contains high-resolution images and *ground-truth vessel masks* (which you can use to safely test your graph extraction code).
*   **APTOS 2019:** Available publicly on Kaggle. It is a massive dataset taken in clinics in India, great for proving the AI works on different ethnicities and camera lighting.
*   **MESSIDOR-2:** A classic benchmark dataset in ophthalmology. (Available via request from the original researchers, or often mirrored on Kaggle).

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

## 🛠️ Implementation Strategy: Image to Heterogeneous Graph Conversion
Replacing CNN feature extraction with classical image processing for graph conversion is the core of our "Green AI" hybrid approach. 

### The "Missing Lesion" Problem (Critical Vulnerability)
If we only extract a vascular skeleton, the model will fail on early-stage DR (Class 1: Mild NPDR). Mild DR is characterized by tiny extravascular lesions (microaneurysms, hemorrhages) rather than twisted veins. Skeletonization algorithms deliberately filter out these tiny isolated dots as "noise." Therefore, a pure-vein graph would blindly classify a Class 1 patient as Healthy.

### The Solution: A Heterogeneous Retinal Graph
To fix this, we must build a graph with multiple node types, using classical DIP to map both the structural veins *and* the lesions.

**1. Robust Preprocessing (Handling Real-World Noise):**
   - **Green Channel Extraction:** Blood vessels and hemorrhages absorb green light maximally (540 nm), making them stand out sharply.
   - **CLAHE:** Apply Contrast Limited Adaptive Histogram Equalization. This classic DIP algorithm fixes uneven camera lighting and shadows, ensuring our fixed-threshold math doesn't break on dark or over-exposed images.

**2. Vascular Extraction (Blue Nodes):**
   - **Skeletonization (Thinning):** Apply Zhang-Suen morphological thinning to the binary vessel image to get a 1-pixel wide line.
   - **Node Detection:** Scan the skeleton using a 3x3 window (1 neighbor = Endpoint, 3+ neighbors = Bifurcation). These are our **Vessel Nodes**.
   - **Edge Tracing (DFS/BFS):** Follow pixels with exactly 2 neighbors to trace the edges between bifurcations. Calculate Length, Tortuosity, and Thickness (via Distance Transform).

**3. Lesion Extraction (Red Nodes):**
   - **Morphological Top-Hat Transform:** Apply a Top-Hat filter to the preprocessed image. This filter is mathematically designed to isolate small, bright, or dark blob structures (microaneurysms and exudates) against the background.
   - **Candidate Lesion Nodes:** Threshold the Top-Hat output to isolate the lesions. Each detected lesion becomes a **Lesion Node**. Assign attributes like area, mean color intensity, circularity, and contrast.

**4. Spatial Connections (The Final Graph):**
   - Connect the Lesion Nodes to the nearest Vessel Nodes using Euclidean distance calculations. 
   - *Result:* The GNN can now analyze both the topological decay of the vascular tree AND the physical proximity of disease lesions, making it highly robust across all ICDR severity classes.

---

## 🤖 AI Implementation: Building an Interpretable GNN

To prevent our graph model from becoming just another "black box," we must use a specific architecture and benchmark its efficiency mathematically.

### 1. Graph Attention Networks (GATs) for Explainable AI (XAI)
Instead of a standard GNN, we will use a **Graph Attention Network (GAT)**. 
- **The "Black Box" Fix:** A GAT learns which nodes are most important for the diagnosis and assigns them an "Attention Score." 
- **The Visualization:** After the model predicts Severe DR, we can extract these attention weights and plot a heatmap directly onto the retinal image. This shows the doctor the exact bifurcations and microaneurysms the AI looked at to make its decision, achieving true clinical Explainable AI (XAI).

### 2. Proving "Green AI" via FLOPs Benchmarking
We cannot just claim our model is eco-friendly; we must prove it mathematically. 
- We will calculate the total **FLOPs (Floating Point Operations)** and parameter count of our GAT.
- We will benchmark it against a standard object detection model (like YOLOv11, which uses ~3.2 Billion FLOPs). Proving that our hybrid model achieves similar accuracy with exponentially fewer mathematical operations solidifies the "Green AI" thesis.

### 3. Libraries Needed
*   **OpenCV & skimage:** For the classical DIP math (CLAHE, Top-Hat, Frangi).
*   **NetworkX (Optional):** Used strictly for visualizing and debugging the graph on your screen to make sure the DIP math worked.
*   **PyTorch Geometric (PyG):** The AI library. It does not need NetworkX; it builds graphs directly from fast mathematical tensors.

### Formatting the Data for the GNN
The GNN expects purely mathematical matrices. Your DIP pipeline must output:
1.  **`x` (Node Features):** 2D Array of node attributes (Area, Intensity, Circularity, Coordinates, Node Type).
2.  **`edge_index` (Connections):** 2D Array mapping which node is connected to which (built via spatial Euclidean distance).
3.  **`y` (Label):** The disease classification (0 to 4).

### Sample Python Pipeline (DIP + GAT)
```python
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool
from skimage.morphology import skeletonize, white_tophat, black_tophat, disk
from skimage.filters import frangi

def extract_heterogeneous_graph(image_path, label=None):
    img = cv2.imread(image_path)
    green_ch = img[:, :, 1]
    
    # 1. Preprocessing (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green_ch)
    
    # 2. Vascular Extraction (Frangi)
    vessel_mask = frangi(enhanced, sigmas=range(1, 4), alpha=0.5, beta=0.5, gamma=15) > 0.05
    skeleton = skeletonize(vessel_mask)
    
    # 3. Lesion Extraction (Top-Hat)
    se = disk(5)
    bright_lesions = white_tophat(enhanced, se) > 30  # Exudates
    dark_lesions = black_tophat(enhanced, se) > 25    # Microaneurysms
    
    nodes = []
    
    # 4. Build Vessel Nodes (Subsampled for efficiency)
    skel_coords = np.argwhere(skeleton)
    for y, x in skel_coords[::10]:  
        mean_val = float(enhanced[y, x]) / 255.0
        nodes.append([1.0, mean_val, 1.0, x / img.shape[1], y / img.shape[0], 0])
        
    # 5. Build Lesion Nodes
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(bright_lesions.astype(np.uint8))
    for i in range(1, num_labels):
        area = float(stats[i, cv2.CC_STAT_AREA])
        cx, cy = centroids[i]
        nodes.append([area, float(enhanced[int(cy), int(cx)])/255.0, 0.8, cx/img.shape[1], cy/img.shape[0], 2])
        
    x_tensor = torch.tensor(nodes, dtype=torch.float)
    
    # 6. Build Spatial Edges (k-NN based on Euclidean distance)
    coords = x_tensor[:, 3:5]
    dist_matrix = torch.cdist(coords, coords)
    edge_index = (dist_matrix < 0.1).nonzero().t()  
    
    # 7. Create PyTorch Data Object
    graph_data = Data(x=x_tensor, edge_index=edge_index)
    if label is not None:
        graph_data.y = torch.tensor([label], dtype=torch.long)
    return graph_data

# --- GAT Model Definition ---
class RetinalGATClassifier(torch.nn.Module):
    def __init__(self, in_features=6, hidden_dim=32, num_classes=5):
        super(RetinalGATClassifier, self).__init__()
        self.conv1 = GATConv(in_features, hidden_dim, heads=4, concat=True)
        self.conv2 = GATConv(hidden_dim * 4, hidden_dim, heads=1, concat=False)
        self.fc = torch.nn.Linear(hidden_dim, num_classes)
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x_graph = global_mean_pool(x, batch)
        return self.fc(x_graph)
```

---

## 📚 Literature Review & Core References

### 1. Multimodal Patient-Centric Models vs. Pure Topological Models
*   **IEEE Reference Paper 1:** [https://ieeexplore.ieee.org/abstract/document/10976726](https://ieeexplore.ieee.org/abstract/document/10976726)
    *   **Context:** This paper proposes a multimodal model ("DRdiag") that uses a CNN to extract image features and a GNN to capture relationships between *patient clinical attributes* (like the duration of diabetes). 
    
    *   **The DRdiag Methodology (Pipeline Breakdown):**
        1. **The Dataset:** Uses 2D Color Fundus Retinal Images alongside tabular clinical metadata (specifically, "how many years this patient has had diabetes"). Labels are 0 to 4 (ICDR scale).
        2. **Image Preprocessing:** Images are resized to 224x224 pixels and augmented (flipped, rotated, blurred) to prevent memorization.
        3. **Branch 1 - The CNN (Image Processing):** The image is fed into a massive CNN (DenseNet121). The CNN squashes the complex image down into a single array of 1024 abstract numbers (feature extractor) and makes an initial guess for the diagnosis.
        4. **Branch 2 - Building the Graph (Patient Population):** They build a *Population Graph*. **Nodes** = Patients (filled with the 1024 CNN numbers + duration of diabetes). **Edges** = Connections between patients who have had diabetes for a similar amount of time.
        5. **The GNN (Message Passing):** The GNN scans this patient social network. It nudges the data of confused patients to be closer to heavily connected neighbors with known severe DR, producing a second diagnosis guess.
        6. **Adaptive Fusion (Final Diagnosis):** The AI passes both the CNN guess (image-based) and the GNN guess (history-based) into a fusion equation. A sliding scale (alpha) blends them to output the final classification.

    *   **Our Counter-Argument / Gap in Literature:** While their model improves prediction by adding patient history, it still relies on a massive, energy-hungry CNN for the image processing portion. Our "Green AI" approach completely eliminates the CNN. Instead of using the GNN to model *patient attributes*, we use classical DIP to construct a physical graph of the *retinal blood vessels* themselves, and use the GNN to classify the actual biological structure. 
    
    *   **Key Defenses for Our Proposal:**
        1. **Eliminating the CNN:** Their model uses a massive 121-layer CNN (DenseNet) to extract a 1024-number abstract array from the image. We replace that massive energy-burning model entirely with pure, elegant, classical Digital Image Processing (Skeletonization).
        2. **No Patient Data Required:** Their model relies on knowing the patient's medical history (how long they've had diabetes). If a new patient walks into a clinic and doesn't know their history, the model breaks. Our model *only* needs the image of the eye.
        3. **True Explainability:** When their model predicts DR, it says, "I predict DR because the CNN saw some abstract pixels, and this patient's history is similar to Sarah's history." When our model predicts DR, it says, "I predict DR because I physically traced the veins, and the topology directly shows abnormal neovascularization and a tortuosity increase of 15%."

### 2. Clinical Grounding: The ICDR Scale and Graph Features
*   **Context:** The International Clinical Diabetic Retinopathy (ICDR) scale defines disease severity (Classes 0 to 4) based on observable physical manifestations on the retina. 
*   **Relevance to our GNN:** The symptoms defined in the ICDR scale directly validate our graph extraction methodology.
    *   *Level 3 (Severe DR) lists "Venous beading"* -> This translates directly to sudden, abnormal variations in our **Thickness (Caliber)** edge feature.
    *   *Level 4 (Proliferative DR) lists "Neovascularization"* (abnormal growth of new blood vessels) -> This translates directly into a massive shift in **Graph Topology** (a sudden explosion of new Nodes and highly tortuous Edges).
*   **Conclusion:** By explicitly coding our DIP pipeline to measure thickness (caliber) and topology, we are perfectly aligning the GNN's input features with the exact clinical metrics doctors use in the ICDR scale.

### 3. Contemporary Approaches (2023-2024) and The "Green AI" Gap
Right now, the absolute cutting edge of DR classification has moved past standard CNNs. 
*   **The Trend:** Researchers use a CNN to find tiny local details (like microaneurysms), and then they pass it to a Vision Transformer (like Meta's DINOv2 or Swin Transformer) because Transformers are incredibly good at looking at the "global context" of the whole eye at once.
*   **Ordinal Regression:** Instead of treating Classes 0, 1, 2, 3, and 4 as completely separate buckets, modern AI treats them as a timeline (Ordinal Regression). The AI is penalized more heavily if it guesses Class 0 when the real answer is Class 4, compared to if it guessed Class 3.

**Topological Graph Extraction (Our Idea is Validated):**
Researchers *are* currently using GNNs to analyze the physical vascular tree of the eye! Just like our plan, they extract the veins, skeletonize them, and define Nodes as bifurcations (where veins split) and Edges as the connecting veins. They use Graph Attention Networks (GATs) to analyze the thickness and curvature, mostly for Artery/Vein (A/V) Classification.

**🎯 How Our Project is Different (The U-Net Gap):**
If researchers are already doing topological graphs, how is our project original? 
*   **Their Pipeline:** Heavy Deep Learning (U-Net for segmentation) $\rightarrow$ Graph $\rightarrow$ Heavy Deep Learning (GNN).
*   **Our Pipeline:** Pure Classical Math (Frangi/Zhang-Suen) $\rightarrow$ Graph $\rightarrow$ Lightweight Deep Learning (GNN).

In almost every single state-of-the-art paper, researchers use a massive deep-learning CNN (called a U-Net) to do the initial extraction of the blood vessels from the image, and *then* they convert it to a graph. Our approach is radically different because we are bypassing the initial deep-learning crutch. By using pure Digital Image Processing to extract the graph natively, our pipeline can run on a standard laptop with zero GPU, whereas their pipelines require massive servers just to extract the initial veins. We are building an ultra-lightweight, eco-friendly version of the bleeding-edge research in ophthalmology.

---

## 📖 AI Evaluation Metrics (Physics & Medical Context)

When evaluating a classification model, we cannot rely on Accuracy alone, especially in medical datasets where healthy patients heavily outnumber sick patients. Here is a formal breakdown of the core benchmarks:

*   **Accuracy (Overall Correctness):** 
    *   *Definition:* The percentage of total correct predictions across the entire dataset (both sick and healthy).
    *   *The Flaw:* If a dataset has 99 healthy images and 1 sick image, an AI that blindly guesses "Healthy" every single time will achieve 99% Accuracy, despite completely failing its medical purpose. Accuracy is a global average and can be easily skewed by unbalanced data.

*   **Precision (The "False Alarm" Metric):** 
    *   *Definition:* Out of all the individual instances the AI *claimed* belonged to a specific disease class, how many *actually* belonged to that class? 
    *   *Physics Analogy:* Similar to precision in physics, it measures reliability. However, in classification, it specifically measures the "False Alarm" rate. If the AI flags 10 patients for Severe DR, but 2 are actually healthy, the Precision is 80%. High Precision means when the AI sounds the alarm, doctors can trust it.

*   **Recall / Sensitivity (The "Missed Disease" Metric):**
    *   *Definition:* Out of all the instances that *actually* belong to a disease class in reality, how many did the AI successfully catch?
    *   *Context:* If there are 10 patients with Severe DR in a clinic, and the AI only identifies 7 of them (missing 3), its Recall is 70%. In the medical field, Recall is arguably the most critical metric, because missing a disease diagnosis (a False Negative) is highly dangerous.

*   **F1-Score:** 
    *   *Definition:* The harmonic mean (a balanced average) of Precision and Recall. 
    *   *Context:* It is impossible to cheat this metric. If a model has 99% Accuracy but 0% Recall (like the blind-guessing example), its F1-Score will plummet to 0. It proves the AI is genuinely balanced in both catching the disease and avoiding false alarms.

*   **Cohen's Kappa:**
    *   *Definition:* A statistical score from 0.0 to 1.0 that measures the agreement between the AI's predictions and the true labels, *adjusted for chance*. 
    *   *Context:* It tells us how much better the AI is performing compared to simply flipping a coin or guessing randomly based on the dataset distribution. A Kappa score above 0.90 indicates outstanding, robust performance.

# Mini Project 1 Analysis Report

## Part A: Deep Dive Analysis

### 1. Model Performance Accuracy
Based on the test cases "This is terrible" and "The movie is upsetting", the **Sentence Transformer** and **OpenAI** models correctly identified the **Negative** sentiment. In contrast, **GloVe** consistently misclassified these as **Positive**.

![Category Analysis for Color](./screenshot/Color.png)

*Figure 1: Comparison table showing GloVe failing on sentiment while OpenAI and Transformers succeed.*

![Sentiment Analysis for 'This is terrible'](./screenshot/This%20is%20terrible.png)
![Sentiment Analysis for 'The movie is upsetting'](./screenshot/The%20movie%20is%20upsetting.png)
*Figure 2 & 3: Comparison table showing GloVe failing on sentiment while OpenAI and Transformers succeed.*

### 2. Why GloVe Failed
GloVe's failure is inherent to its architecture. Our implementation uses `averaged_glove_embeddings_gdrive`, which computes the arithmetic mean of individual word vectors.
* **Loss of Context**: GloVe treats the sentence as a "Bag of Words." It doesn't understand that "terrible" modifies the subject; it just sees the word in isolation.
* **Vector Bias**: In the GloVe 50d space, common words like "is" or "this" might carry unexpected weights that pull the averaged vector toward the "Positive" cluster, especially when the sentence is short.

### 3. Word Order Insights
This experiment reveals that word order is crucial for semantic meaning. Since GloVe averages vectors ($V_{avg} = \frac{1}{n}\sum V_{word}$), the inputs "Chocolate Milk" and "Milk Chocolate" produce identical embeddings, leading to the same classification. Transformer-based models use attention mechanisms to weight words based on their position, allowing them to distinguish between these nuances.

---

## Part B: Model Comparison

Below is a comparative analysis based on the four required dimensions:

| Dimension | GloVe (25d/50d) | Sentence Transformers | OpenAI (Small/Large) |
| :--- | :--- | :--- | :--- |
| **Accuracy** | **Low**: Failed on basic sentiment tasks. | **High**: Reliable on short/medium text. | **Highest**: Best performance on nuanced text. |
| **Dim vs Perf** | 25d-50d: Marginal gains. Higher dim didn't fix logic errors. | 384d: Excellent balance of size and semantic depth. | 1536d-3072d: Massive feature space for complex tasks. |
| **Speed** | **Instant**: Runs locally with simple math. | **Fast**: Local inference, no network lag. | **Slower**: Dependent on API latency (~1s). |
| **Word Order** | **No sensitivity**: Averaging ignores sequence. | **High sensitivity**: Context-aware encoding. | **Highest sensitivity**: State-of-the-art understanding. |

### Dimensionality Observation
As seen in the side-by-side comparison of **GloVe 25d** and **50d**, increasing dimensionality slightly shifted the confidence scores (e.g., "Food" shifted from 20.7% to 21.0%), but the fundamental classification remained largely static. This proves that for semantic understanding, **model architecture (Transformers) outweighs raw vector size (GloVe)**.

1. "25d"

    ![25d](./screenshot/25d.png)

2. "50d"

    ![50d](./screenshot/50d.png)

### Confidence Score Interpretation
The pie charts show that even when a model is correct, the confidence scores are often close (e.g., 53.2% vs 46.8% for OpenAI Small). This is due to the `exp()` function in the `cosine_similarity` implementation, which squashes the differences between vectors to ensure positive values for visualization.

---

## Part C: Real-World Applications

This section analyzes how word position influences semantic meaning and category assignment across three experimental groups.

### Group 1: Food Products (Chocolate vs. Milk)
* **Categories**: Chocolate, Milk, Food, Health
* **Sentences**: 
    1. "Chocolate milk"

    ![Chocolate milk](./screenshot/Chocolate%20milk.png)

    2. "Milk chocolate"

    ![Milk chocolate](./screenshot/Milk%20chocolate.png)

* **Word Position and Meaning**: In the first sentence, "Chocolate" acts as an adjective modifying the noun "Milk," describing a beverage. In the second, the roles reverse, describing a specific type of confectionery.
* **Category Change Analysis**: 
    * **GloVe**: Failed to change assignment because the average of the two vectors remains constant regardless of position.
    * **OpenAI**: Assigned "Milk" to both but showed adjusted confidence scores, indicating the model detected the change in the head noun.

### Group 2: Home and Garden (Dog Fence vs. Safe Garden)
* **Categories**: Home, Pets, Garden, Safety
* **Sentences**: 
    1. "Dog safe fence for garden"

    ![Dog safe fence for garden](./screenshot/Dog%20safe%20fence%20for%20garden.png)

    2. "Garden for safe dog"

    ![Garden for safe dog](./screenshot/Garden%20for%20safe%20dog.png)

* **Word Position and Meaning**: Sentence 1 focuses on a physical object (a fence) intended for a garden. Sentence 2 describes the garden itself as a safe environment for a pet.
* **Category Change Analysis**: 
    * **Sentence Transformers**: Successfully reassigned the top category from **Pets** to **Garden**. This change occurs because the transformer architecture recognizes "Garden" as the primary subject in the second sentence.
    * **GloVe**: Remained static at "Home," showing that simple averaging cannot capture the shift in focus from the object to the environment.

### Group 3: Weather and Disasters (Flood vs. Rain)
* **Categories**: Weather, Disaster, Water, Safety
* **Sentences**: 
    1. "Flood of rain"

    ![Flood of rain](./screenshot/Flood%20of%20rain.png)

    2. "Rain causing a flood"

    ![Rain causing a flood](./screenshot/Rain%20causing%20a%20flood.png)

* **Word Position and Meaning**: The first sentence uses "Flood" as a quantifier for the weather event (rain), while the second uses "Rain" as a causal agent for a disaster (flood).
* **Category Change Analysis**: 
    * **OpenAI & Transformers**: Both assigned "Disaster" as the top category. The shift in word position helped the models identify the causal relationship ("causing"), which prioritizes the disaster outcome over the weather condition.
    * **GloVe**: Assigned "Weather" to both, as it cannot process the causal verb "causing" and simply averages the weights of all individual words.

### Conclusion on Semantic Shifts
The experiments confirm that for GloVe, meaning is a fixed sum of its parts. For Transformer-based models, the category assignment changes because word position determines the hierarchical structure of the sentence, allowing the model to identify which word is the "head" or the primary subject.
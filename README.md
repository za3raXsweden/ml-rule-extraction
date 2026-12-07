# ML Rule Extraction Playground

Train a small Random Forest and compare two ways to explain its predictions with human-readable IF–THEN rules. The app runs in your browser using HTML, CSS, vanilla JavaScript, and Canvas.

## Run locally

From the repository directory in Ubuntu WSL2:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [http://localhost:8000](http://localhost:8000) in your browser. The default experiment runs on load. Change the controls and select **Run experiment** to apply them.

## What the experiment does

1. **Generate data.** Sample two coordinates, `x` and `y`, from −1 to 1. Points inside a circle are class 1. The noise setting gives each label an independent chance of flipping. The seed makes the experiment repeatable.
2. **Train the Random Forest.** Use 70% of the points to train 25 CART-style decision trees. Each tree gets a bootstrap sample and considers one randomly chosen feature at each split. A split minimizes weighted Gini impurity, which measures how mixed the labels are in its children. The forest predicts by majority vote. Its settings are fixed so the surrogate controls can change independently.
3. **Extract a Decision Tree Surrogate.** Relabel the training points with the forest’s predictions and fit a single tree that considers both features at each split. The maximum depth and minimum leaf size control its complexity. Each root-to-leaf path becomes a rule. Those paths cover the entire feature space.
4. **Extract a Greedy Rule Mining list.** On the same forest-labeled training points, try conditions at 15 evenly spaced positions in the sorted values of each feature. Grow conjunctions of up to four conditions by choosing the next condition with the largest precision increase. Among the resulting rules that satisfy the training thresholds, choose the one with the most correct assignments. Remove its covered rows and repeat, up to 12 rules. At prediction time, the first matching rule wins. The majority class of the remaining training rows provides the fallback.
5. **Evaluate.** The remaining 30% of the data is held out from forest training and rule extraction. The forest predicts labels for these points, and the dashboard compares both rule sets against those predictions.

## Read the metrics

| Metric | Definition on the held-out data |
| --- | --- |
| Fidelity | Method predictions that match the forest ÷ all points. Includes fallback predictions. |
| Coverage | Points assigned to a rule ÷ all points. Overall method coverage excludes fallback assignments. |
| Precision | Points assigned to a rule that match the forest ÷ points assigned to that rule. A dash means the rule received zero points. |
| Support | Points assigned to a rule that match the forest ÷ all points. |

Greedy thresholds apply during training, so measured evaluation precision and coverage can differ. The app uses full-precision split values internally and rounds the displayed conditions to four decimal places.

Use the **View** selector to switch between the original dataset labels, the forest, and either extraction method. For the model views, colored tiles show predictions across the feature space and dots show held-out points. Hover over a dot to inspect its labels. Select a rule to highlight the region where that rule is the first match.

## Four-minute walkthrough

- **0:00–0:45** Show the generated labels and explain how noise flips labels. Switch to the Random Forest view.
- **0:45–1:45** Select a surrogate rule and trace its conditions on the chart. Lower the maximum depth to 2, rerun, and compare the rule count and fidelity.
- **1:45–2:45** Select a greedy rule and explain first-match order. Raise minimum coverage to see how requiring broader rules changes the list.
- **2:45–4:00** Compare the fidelity and coverage cards and the three metrics on a single rule. Point out that the rule sets are evaluated on held-out points using the forest’s predictions as the reference.

## Code structure

- `index.html` contains the settings, chart, comparison, and explanations.
- `style.css` styles the dashboard and stacks panels on narrow screens.
- `app.js` starts with data generation, tree and forest training, rule extraction, and evaluation. `runExperiment` ties the pipeline together. `startPlayground` handles controls and Canvas drawing.

# SB-Net

## 🛠 Installation & Software Usage Guide  

### Prerequisites  
Before running this application, make sure you have installed the following dependencies:
- pandas
- numpy
- matplotlib
- sklearn

### Steps
1. **Prepare the Dataset**  
   - Download the datasets:
      - CTU-13
      - NCC
      - NCC-2
   - Place all datasets into the `/Datasets/` folder following the structure and guidelines described in `/Datasets/README.txt`.

2. **Data Preprocessing**
	-	Run the Jupyter Notebook script `data_maker_{dataset}.ipynb` for each dataset to generate the train and test files.
	-	Combine all `train` files by running `train_combiner.py`.
   
3. **Data Splitting**
	-	Execute `combined_train_test_maker.ipynb` to split `combined_train.csv` into `train` and `test` datasets ready for use.

4. **Ensamble Feature Selection**
	-	Run the script `rank_aggragation.py` to perform ensemble feature selection using multiple methods.
	-	The feature ranking results will be used by `borda_score.py` to aggregate ranking scores into a final result.

5. **Cascade Learner Classification**
	-	Step 1: Run `looping_classification.ipynb` to find the best algorithm combination for the two-stage cascade classification.
	-	Step 2: Run `looping_features.ipynb` to determine the optimal number of features based on classification performance.

6. **Evaluasi Model**
	-	Finally, run `final_classification_test.py` to test the model’s performance on the prepared test data.


dataset:
- combined_train.csv
- train-test.csv
- train-train.csv
- test data from ctu-13, ncc, and ncc-2

data splitting:
- combined_train.csv --(train_train_test_maker.ipynb)--> train-train.csv & train-test.csv

ensemble feature selection:
- train-train.csv --(rank_aggragation.ipynb)--> table 3 (from SB-Net)
- hasil dari rank aggregation --(borda_score.py)--> figure 6 (from SB-Net)

cascade learner classification:
- train-train.csv & train-test.csv --(looping_classification.py)--> table 4 & fig 7 (from SB-Net)

- train-train.csv & train-test.csv with best model--(looping_features.py)--> table 5 & fig 8 (from SB-Net)
result: 11 TotBytes, Dur, State, udp, SrcBytes, tcp, Dport, Sport, TotPkts, Label, Dir

model evaluation:
- test data from ctu-13, ncc, and ncc-2 & combined_Train.csv --(final_classification_test.py)--> table 6 & 7

- table 9 & 10 from check_depth_29....py
- figure 10 & 11 from RUS.ipynb & SMOTE.ipynb
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import time

depth_list = [30,31,32,33,34,35,36,37,38,39,40]

feature_cols = [
    'Dport',
    'Sport',
    'TotBytes',
    'SrcBytes',
    'State',
    'Dur',
    'TotPkts',
    'tcp',
    'Dir',
    'udp',
    'igmp',
    'icmp',
    'rtcp',
    'rtp',
    'arp',
    'ipx/spx',
    'ipv6-icmp',
    'rarp',
    'pim',
    'ipv6',
    'llc',
    'esp',
    'gre',
    'udt',
    'unas',
    'ipnip',
    'rsvp'
]

train_path = 'train-train.csv'
test_path = 'train-test.csv'

log_file = "logs/stage1_rf_depth_tuning_30-40.log"

# reset log
open(log_file,"w").close()

def log_message(message):
    with open(log_file,"a") as f:
        f.write(message+"\n")

def stage1_label(label):
    return 0 if label=='normal' else 1

def stage2_label(label):
    return 1 if 'spam' in label else 0

df_train_og=pd.read_csv(train_path)
df_test_og=pd.read_csv(test_path)

for depth in depth_list:

    log_message("\n==============================")
    log_message(f"Testing Random Forest max_depth = {depth}")
    log_message("==============================")

    for col_index in range(21,len(feature_cols)):

        log_message(f"Processing dataset: {train_path}")

        df_train=df_train_og.copy()
        df_train=df_train.drop(columns=feature_cols[col_index+1:],errors='ignore')

        log_message(str(len(df_train.columns))+" "+", ".join(list(df_train.columns)))

        df_train['Stage1_Label']=df_train['Label'].apply(stage1_label)

        x_train_stage1=df_train.drop(columns=['Label','Stage1_Label'])
        y_train_stage1=df_train['Stage1_Label']

        # =================
        # Stage 1
        # =================

        log_message('--- Stage 1 with Random Forest ---')

        stage1_model=RandomForestClassifier(
            criterion='gini',
            max_depth=depth,
            random_state=42,
            n_jobs=-1
        )

        start=time.time()
        stage1_model.fit(x_train_stage1,y_train_stage1)
        log_message(f"Training Time: {time.time()-start:.5f} seconds")

        tree_depths=[tree.get_depth() for tree in stage1_model.estimators_]

        log_message(
            f"Random Forest Depths -> Avg:{np.mean(tree_depths):.2f}, "
            f"Max:{np.max(tree_depths)}, Min:{np.min(tree_depths)}"
        )

        df_test=df_test_og.copy()
        df_test=df_test.drop(columns=feature_cols[col_index+1:],errors='ignore')

        df_test['Stage1_Label']=df_test['Label'].apply(stage1_label)

        x_test_stage1=df_test.drop(columns=['Label','Stage1_Label'])
        y_test_stage1=df_test['Stage1_Label']

        start=time.time()
        y_pred_stage1=stage1_model.predict(x_test_stage1)
        log_message(f"Testing Time: {time.time()-start:.5f} seconds")

        log_message(classification_report(y_test_stage1,y_pred_stage1,digits=4))
        log_message(str(confusion_matrix(y_test_stage1,y_pred_stage1)))

        # =================
        # Stage 2
        # =================

        train_stage2=df_train[df_train['Stage1_Label']==1].copy()
        test_stage2=df_test[y_pred_stage1==1].copy()

        if len(test_stage2)==0:
            log_message("No samples for Stage2")
            continue

        train_stage2['Stage2_Label']=train_stage2['Label'].apply(stage2_label)
        test_stage2['Stage2_Label']=test_stage2['Label'].apply(stage2_label)

        x_train_stage2=train_stage2.drop(columns=['Label','Stage1_Label','Stage2_Label'])
        y_train_stage2=train_stage2['Stage2_Label']

        x_test_stage2=test_stage2.drop(columns=['Label','Stage1_Label','Stage2_Label'])
        y_test_stage2=test_stage2['Stage2_Label']

        log_message("------ Stage 2 with Decision Tree ------")

        stage2_model=DecisionTreeClassifier(
            criterion='gini',
            random_state=42
        )

        start=time.time()
        stage2_model.fit(x_train_stage2,y_train_stage2)
        log_message(f"Training Time: {time.time()-start:.5f} seconds")

        log_message(f"Tree Depth (Stage2): {stage2_model.get_depth()}")

        y_pred_stage2=stage2_model.predict(x_test_stage2)

        log_message(classification_report(y_test_stage2,y_pred_stage2,digits=4))
        log_message(str(confusion_matrix(y_test_stage2,y_pred_stage2)))

log_message("All loops completed")
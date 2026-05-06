import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def load_data(path):
    df = pd.read_csv(path)

    df = df[df['final_quality'] == 'yes']
    df = df.dropna(subset=['final_icdr'])

    df['age'] = df['age'].replace('>= 90', 90)

    clinical = [
        'age','sex','dm_time','insulin','oraltreatment_dm',
        'systemic_hypertension','insurance','educational_level',
        'alcohol_consumption','smoking','obesity',
        'vascular_disease','acute_myocardial_infarction',
        'nephropathy','neuropathy','diabetic_foot'
    ]

    for col in clinical:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df[clinical] = df[clinical].fillna(0)
    df['label'] = df['final_icdr'].astype(int)

    return df


def split_data(df):
    gss = GroupShuffleSplit(test_size=0.3, random_state=42)
    train_idx, temp_idx = next(gss.split(df, groups=df['patient']))

    train_df = df.iloc[train_idx]
    temp_df = df.iloc[temp_idx]

    gss2 = GroupShuffleSplit(test_size=0.5, random_state=42)
    val_idx, test_idx = next(gss2.split(temp_df, groups=temp_df['patient']))

    val_df = temp_df.iloc[val_idx]
    test_df = temp_df.iloc[test_idx]

    return train_df, val_df, test_df
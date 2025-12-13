# generate_synthetic.py - same as Phase A generator
import argparse, random, numpy as np, pandas as pd
from datetime import datetime
def generate_rows(n):
    rows = []
    start_ts = int(datetime.now().timestamp())
    for i in range(n):
        user_id = f"user_{random.randint(1,5000)}"
        amount = float(max(1.0, round(np.random.exponential(scale=2000) + np.random.normal(0,50),2)))
        currency = random.choice(['INR','USD','EUR','GBP'])
        merchant_id = f"m_{random.randint(1,500)}"
        merchant_country = random.choice(['IN','US','GB','AE','SG','CN','BR'])
        device_type = random.choice(['mobile','web','pos'])
        timestamp = start_ts + i
        card_present = random.choice([True, False])
        prob = 0.01
        if amount > 10000: prob += 0.15
        if merchant_country not in ['IN','US']: prob += 0.05
        if device_type == 'pos' and not card_present: prob += 0.1
        label = 1 if random.random() < prob else 0
        rows.append({'transaction_id': str(1000000+i),'user_id':user_id,'amount':amount,'currency':currency,'merchant_id':merchant_id,'merchant_country':merchant_country,'device_type':device_type,'timestamp':timestamp,'card_present':card_present,'label':label})
    return pd.DataFrame(rows)
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=int, default=50000)
    p.add_argument('--out', type=str, default='data/synthetic_fraud.csv')
    args = p.parse_args()
    df = generate_rows(args.rows)
    import os; os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    df.to_csv(args.out, index=False)
    print('Saved', args.out)
if __name__=='__main__':
    main()

python main.py --optimizer adam

# 2. Ballistic with 100% collision data
python main.py --optimizer ballistic --collision-subset 1.0

# 3. Ballistic with 5% collision data (faster)
python main.py --optimizer ballistic --collision-subset 0.05


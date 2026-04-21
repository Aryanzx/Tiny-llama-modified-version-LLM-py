import random

# read original data
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# how many times to repeat
repeat_times = 20   # change to 10, 50, 100 etc.

with open("big_data.txt", "w", encoding="utf-8") as f:
    for i in range(repeat_times):
        f.write(text + "\n")

print("Done! big_data.txt created")

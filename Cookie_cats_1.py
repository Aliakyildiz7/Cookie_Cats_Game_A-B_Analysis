import sqlite3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
import math
ALPHA = 0.05 #Standard Significance Level


def find_z_and_p_values(xa, na, xb, nb):
    p_a, p_b = xa / na, xb / nb
    p_pool = (xa + xb) / (na + nb)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1/na + 1/nb))
    z = (p_a - p_b) / se_pool
    p_value = 2 * norm.sf(abs(z))
    #print(f"z = {z:.3f}, p-value = {p_value:.4f}")
    return z, p_value


#Installation
df = pd.read_csv("cookie_cats.csv")

conn = sqlite3.connect(":memory:")
df.to_sql("cookie_cats", conn, index=False)
cursor = conn.cursor()
print(pd.read_sql(("SELECT * FROM cookie_cats LIMIT 10"), conn))

#PART1
"Checking Data Quality"

#Checking if duplicate ids exists
duplicate_count = cursor.execute("SELECT COUNT(*) - COUNT(DISTINCT(userid)) FROM cookie_cats").fetchone()[0]
if duplicate_count == 0:
    print("There is no duplicate id in the table")
else:
    print(f"There are {duplicate_count} duplicate_ids")



#Outlier sum_gameround Detection #IQR but actually not suitable for this distribution, but simple
#Those could be due to bad data, bot, or really ambitious players. That's why it deserves its own table
rounds = np.array([row[0] for row in cursor.execute("SELECT sum_gamerounds FROM cookie_cats").fetchall()])
q1, q2, q3, q4 = np.percentile(rounds, [25, 50, 75, 100])
lower, upper = q1 - 1.5*(q3-q1), q3 + 15*(q3-q1) #This method cut too many (circa 10 %) from top outliers, so I readjusted the coefficicent to 15. Now it cuts around 0.3 %


cursor.execute(f"CREATE TABLE OUTLIERS AS SELECT * FROM cookie_cats WHERE sum_gamerounds < {lower} OR sum_gamerounds > {upper}")
cursor.execute(f"DELETE FROM cookie_cats WHERE sum_gamerounds < {lower} OR sum_gamerounds > {upper}")

values = [row[0] for row in (cursor.execute("SELECT sum_gamerounds FROM cookie_cats").fetchall())]
plt.hist(values, bins=100)
plt.show()


#PART 2
"Partition of versions"
cursor.execute("CREATE TABLE GATE_30 AS SELECT * FROM cookie_cats WHERE version = 'gate_30'")
cursor.execute("CREATE TABLE GATE_40 AS SELECT * FROM cookie_cats WHERE version = 'gate_40'")
gate30_count = cursor.execute("SELECT COUNT(*) FROM GATE_30").fetchone()[0]
gate40_count = cursor.execute("SELECT COUNT(*) FROM GATE_40").fetchone()[0]
print(f"{gate30_count} people played gate_30. {gate40_count} people played gate_40")

gate30_percentage = (100 * gate30_count) / (gate30_count + gate40_count)
gate_40percentage = 100 - gate30_percentage
print(f"{gate30_percentage:.2f} percent of players had the gate_30, while {gate_40percentage:.2f} percent of players had the gate_40")

#PART3
"Statistical Analysis of conversions(r0, r1, r7) depending on gates"

#Players who never played
gate30_no_play_count = cursor.execute("SELECT COUNT(*) FROM GATE_30 WHERE sum_gamerounds= 0").fetchall()[0][0]
gate40_no_play_count = cursor.execute("SELECT COUNT(*) FROM GATE_40 WHERE sum_gamerounds= 0").fetchall()[0][0]

gate_30_no_play_percentage = (100 * gate30_no_play_count) / gate30_count
gate_40_no_play_percentage = (100 * gate40_no_play_count) / gate40_count
print(f"{gate_30_no_play_percentage: .2f} percent of players at gate_30 never played a game.")
print(f"{gate_40_no_play_percentage: .2f} percent of players at gate_40 never played a game.")

no_play_change = gate_40_no_play_percentage - gate_30_no_play_percentage
if no_play_change >= 0:
    print(f"There is a {no_play_change: .2f} increase in players who never played a game in transition from gate_30 to gate_40 ")
else:
    print(f"There is a {-no_play_change: .2f} decrease in players who never played a game in transition from gate_30 to gate_40 ")


z_score_no_play, p_no_play = find_z_and_p_values(gate30_no_play_count, gate30_count, gate40_no_play_count, gate40_count)
if p_no_play < ALPHA:
    print(f"z_score for never_played conversions of two gates is {z_score_no_play: .2f}.p_values is {p_no_play: .3f}, which is smaller than 0.05;"
          f" which means the difference in no play conversions is statistically SIGNIFICANT.")
else:
    print(f"z_score for never_played conversions of two gates is {z_score_no_play: .2f}.p_values is {p_no_play: .3f}, which is bigger than 0.05;"
          f" which means the difference in no play conversions is statistically INSIGNIFICANT.")
print("")

#RETENTION_1
gate_30_r1_count = cursor.execute("SELECT COUNT(*) FROM GATE_30 WHERE retention_1 = 1").fetchone()[0]
gate_40_r1_count = cursor.execute("SELECT COUNT(*) FROM GATE_40 WHERE retention_1 = 1").fetchone()[0]

gate_30_r1_percentage = (100 * gate_30_r1_count) / gate30_count
gate_40_r1_percentage = (100 * gate_40_r1_count) / gate40_count
print(f"{gate_30_r1_percentage: .2f} percent of gate_30 players have played one day after installation.")
print(f"{gate_40_r1_percentage: .2f} percent of gate_40 players have played one day after installation.")

r1_change = gate_40_r1_percentage-gate_30_r1_percentage
if r1_change >= 0:
    print(f"There is a {r1_change: .2f} increase in retention1 in transition from gate_30 to gate_40 ")
else:
    print(f"There is a {-r1_change: .2f} decrease in retention1 in transition from gate_30 to gate_40 ")


#print(gate_30_r1_count, gate30_count, gate_40_r1_count, gate40_count)
z_score_r1, p_r1 = find_z_and_p_values(gate_30_r1_count, gate30_count, gate_40_r1_count, gate40_count)
if p_r1 < ALPHA:
    print(f"z_score for retention1 conversions of two gates is {z_score_r1: .2f}.p_values is {p_r1: .3f}, which is smaller than 0.05;"
          f" which means the difference in r1 conversions is statistically SIGNIFICANT.")
else:
    print(f"z_score for retention1 conversions of two gates is {z_score_r1: .2f}.p_values is {p_r1: .3f}, which is bigger than 0.05;"
          f" which means the difference in r1 conversions is statistically INSIGNIFICANT.")
print()



#RETENTION_7
gate_30_r7_count = cursor.execute("SELECT COUNT(*) FROM GATE_30 WHERE retention_7 = 1").fetchone()[0]
gate_40_r7_count = cursor.execute("SELECT COUNT(*) FROM GATE_40 WHERE retention_7 = 1").fetchone()[0]

gate_30_r7_percentage = (100 * gate_30_r7_count) / gate30_count
gate_40_r7_percentage = (100 * gate_40_r7_count) / gate40_count
print(f"{gate_30_r7_percentage: .2f} percent of gate_30 players have played seven days after installation.")
print(f"{gate_40_r7_percentage: .2f} percent of gate_40 players have played seven days after installation.")

r7_change = gate_40_r7_percentage-gate_30_r7_percentage
if r7_change >= 0:
    print(f"There is a {r7_change: .2f} increase in retention7 in transition from gate_30 to gate_40 ")
else:
    print(f"There is a {-r7_change: .2f} decrease in retention7 in transition from gate_30 to gate_40 ")


#print(gate_30_r7_count, gate30_count, gate_40_r7_count, gate40_count)
z_score_r7, p_r7 = find_z_and_p_values(gate_30_r7_count, gate30_count, gate_40_r7_count, gate40_count)
if p_r7 < ALPHA:
    print(f"z_score for retention7 conversions of two gates is {z_score_r7: .2f}.p_values is {p_r7: .4f}, which is smaller than 0.05;"
          f" which means the difference in r7 conversions is statistically SIGNIFICANT.")
else:
    print(f"z_score for retention7 conversions of two gates is {z_score_r1: .2f}.p_values is {p_r7: .4f}, which is bigger than 0.05;"
          f" which means the difference in r7 conversions is statistically INSIGNIFICANT.")
print()


#Part4
"Percentage Analysis of gamerounds"
gate30_avg_round = round(cursor.execute("SELECT AVG(sum_gamerounds) FROM GATE_30").fetchone()[0],2)
gate40_avg_round = round(cursor.execute("SELECT AVG(sum_gamerounds) FROM GATE_40").fetchone()[0],2)

increment_round = gate40_avg_round - gate30_avg_round
percent_increase = (100 * increment_round) / gate30_avg_round
print(f"Players in gate_30 played an average of {gate30_avg_round} rounds")
print(f"Players in gate_40 played an average of {gate40_avg_round} rounds")
if increment_round >= 0:
    print(f"There is a {percent_increase: .2f}% increase in  average played rounds in transition to gate40 from gate30")
else:
    print(f"There is a {-percent_increase: .2f}% decrease in average played rounds in transition to gate40 from gate30")


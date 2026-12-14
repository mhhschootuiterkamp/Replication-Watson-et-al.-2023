#Replication-script for:
#A comment on “In adults with advanced lung disease, the 1-minute sit-to-stand test underestimates exertional desaturation compared with the 6-minute walk test: an observational study”

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

#Load data
df_data = pd.read_excel("1-s2.0-S1836955323000024-mmc1.xlsx", sheet_name = "Dataset", header = 1).drop(0)
n = len(df_data)

#Reproduction of Table 1
df_Table1 = pd.DataFrame(columns = ["Characteristic","Value","Bracketed value"])
df_Table1['Characteristic'] = ("Age (yr), mean (SD)",
                               "Body mass index (kg/m2), mean (SD)",
                               "Sex, n (%) male",
                               "Ethnicity, n (%)",
                               "Caucasian",
                               "Asian",
                               "ATSI",
                               "Primary respiratory diagnosis, n (%)",
                               "Alpha-1 antitrypsin deficiency/asthma/COPD",
                               "cystic fibrosis or non-cystic fibrosis bronchiectasis",
                               "interstitial lung disease",
                               "interstitial pulmonary fibrosis",
                               "pulmonary arterial hypertension",
                               "post lung transplant",
                               "other",
                               "FEV1 (L), mean (SD)",
                               "FVC (L), mean (SD)",
                               "On LTOT, n (%)",
                               "O2 flow rate used during both tests, n (%)",
                               "room air",
                               "1 to 4 L/min",
                               "5 to 8 L/min",
                               "9 to 12 L/min",
                               "13 to 15 L/min",
                               "Required at least one rest during the 6MWT, n (%)",
                               "Used a four-wheeled walker during the 6MWT, n (%)"
                               )
df_Table1['Value'] = (df_data['Age'].mean(),
                      (df_data['Weight (kg)'].drop([32,62,76])/df_data['Height (m)'].drop([32,62,76])/df_data['Height (m)'].drop([32,62,76])).mean(),
                      df_data['Gender (1 male; 2 female)'].value_counts()[1],
                      np.nan,
                      df_data['Ethnicity (1=caucasian, 2=asian, 3= ATSI)'].value_counts()[1],
                      df_data['Ethnicity (1=caucasian, 2=asian, 3= ATSI)'].value_counts()[2],
                      df_data['Ethnicity (1=caucasian, 2=asian, 3= ATSI)'].value_counts()[3],
                      np.nan,
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[1,4,12,'4,6', '4, 7']].sum(),
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[2,5, '2, 10']].sum(),
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[6,'4,6']].sum(),
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[7,'4, 7']].sum(),
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[9]].sum(),
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[10,'2, 10']].sum(),
                      df_data['Principal Diagnoses (1=Asthma, 2=Bronchiectasis, 3=Bronciolitis obliterans, 4=COPD, 5=Cystic fibrosis, 6=ILD, 7=IPF, 8=Lobectomy, 9=PAH, 10=Transplant, 11= asbestosis, 12= A1AT, 13=CTEPH, 14=other)'].value_counts()[[3,8,11,13,14]].sum(),
                      df_data['FEV1 (L)'].drop(30).mean(),
                      df_data['FVC (L)'].drop(30).mean(),
                      df_data['On LTOT (1=Yes, 2=No)'].value_counts()[1],
                      np.nan,
                      df_data['Ventilation'].value_counts()[0],
                      df_data['Ventilation'].value_counts()[[2,3,4]].sum(),
                      df_data['Ventilation'].value_counts()[[5,6,7,8]].sum(),
                      df_data['Ventilation'].value_counts()[[10]].sum(),
                      df_data['Ventilation'].value_counts()[[15]].sum(),
                      df_data['Rests.1'].astype(bool).sum(),
                      df_data['Walking Aids (0=nil, 1=4WW, 2= walking stick)'].value_counts()[1],
                      )
df_Table1['Bracketed value'] = (df_Table1['Value'] / n).round(decimals = 2) * 100
df_Table1['Bracketed value'][0] = round(df_data['Age'].std(),0)
df_Table1['Bracketed value'][1] = round((df_data['Weight (kg)'].drop([32,62,76])/df_data['Height (m)'].drop([32,62,76])/df_data['Height (m)'].drop([32,62,76])).std(),0)
df_Table1['Bracketed value'][15] = round(df_data['FEV1 (L)'].drop(30).std(),2)
df_Table1['Bracketed value'][16] = round(df_data['FVC (L)'].drop(30).std(),2)        

#Reproduction of Table 2
df_Table2 = pd.DataFrame(columns = ["6MWT \ 1minSTS","Mild","Moderate","Severe","Total"])     
df_Table2['6MWT \ 1minSTS'] = ('Mild','Moderate','Severe','Total')      
df_Table2['Mild'] = (len(df_data[(df_data['SpO2 Nadir'] >= 90) & (df_data['SpO2 Nadir.1'] >= 90)]),
                     len(df_data[(df_data['SpO2 Nadir'] >= 90) & (85 <= df_data['SpO2 Nadir.1']) & (df_data['SpO2 Nadir.1'] < 90)]),
                     len(df_data[(df_data['SpO2 Nadir'] >= 90) & (df_data['SpO2 Nadir.1'] < 85)]),
                     len(df_data[(df_data['SpO2 Nadir'] >= 90)]),
                     )
df_Table2['Moderate'] = (len(df_data[(85 <= df_data['SpO2 Nadir']) & (df_data['SpO2 Nadir'] < 90) & (df_data['SpO2 Nadir.1'] >= 90)]),
                     len(df_data[(85 <= df_data['SpO2 Nadir']) & (df_data['SpO2 Nadir'] < 90)  & (85 <= df_data['SpO2 Nadir.1']) & (df_data['SpO2 Nadir.1'] < 90)]),
                     len(df_data[(85 <= df_data['SpO2 Nadir']) & (df_data['SpO2 Nadir'] < 90)  & (df_data['SpO2 Nadir.1'] < 85)]),
                     len(df_data[(85 <= df_data['SpO2 Nadir']) & (df_data['SpO2 Nadir'] < 90)])
                     )
df_Table2['Severe'] = (len(df_data[(df_data['SpO2 Nadir'] < 85) & (df_data['SpO2 Nadir.1'] >= 90)]),
                     len(df_data[(df_data['SpO2 Nadir'] < 85) & (85 <= df_data['SpO2 Nadir.1']) & (df_data['SpO2 Nadir.1'] < 90)]),
                     len(df_data[(df_data['SpO2 Nadir'] < 85) & (df_data['SpO2 Nadir.1'] < 85)]),
                     len(df_data[(df_data['SpO2 Nadir'] < 85)]),
                     )
df_Table2['Total'] = df_Table2['Mild'] + df_Table2['Moderate'] + df_Table2['Severe']

#Reproduction of the values in Figure 1a (mean + standard deviation)
df_fig1a = pd.DataFrame(columns = ["Time + statistic","6MWT","1minSTS"])
df_fig1a['Time + statistic'] = ('0 (mean)','0 (standard deviation)','1 (mean)','1 (standard deviation)','6 (mean)','6 (standard deviation)')
df_fig1a['6MWT'] = (df_data['SpO2 Pre.1'].mean(),
                   df_data['SpO2 Pre.1'].std(),
                   df_data['SpO2 at 1 minute'].mean(),
                   df_data['SpO2 at 1 minute'].std(),
                   df_data['SpO2 Post.1'].mean(),
                   df_data['SpO2 Post.1'].std(),
                   )
df_fig1a['1minSTS'] = (df_data['SpO2 Pre'].mean(),
                   df_data['SpO2 Pre'].std(),
                   df_data['SpO2 Post'].mean(),
                   df_data['SpO2 Post'].std(),
                   np.nan,
                   np.nan
                   )

#Reproduction of the values in Figure 1b (mean + standard deviation)
df_fig1b = pd.DataFrame(columns = ["Time + statistic","6MWT","1minSTS"])
df_fig1b['Time + statistic'] = ('0 (mean)','0 (standard deviation)','1 (mean)','1 (standard deviation)','6 (mean)','6 (standard deviation)')
df_fig1b['6MWT'] = (df_data['HR pre '].mean(),
                   df_data['HR pre '].std(),
                   df_data['HR at 1 minute'].drop(62).mean(),
                   df_data['HR at 1 minute'].drop(62).std(),
                   df_data['HR post '].mean(),
                   df_data['HR post '].std(),
                   )
df_fig1b['1minSTS'] = (df_data['HR Pre'].mean(),
                   df_data['HR Pre'].std(),
                   df_data['HR Post'].mean(),
                   df_data['HR Post'].std(),
                   np.nan,
                   np.nan
                   )

#Repdoruction of Figure 2a
fig, ax = plt.subplots()
sm.graphics.mean_diff_plot(df_data['SpO2 Nadir'],df_data['SpO2 Nadir.1'], ax = ax)
ax.set_xlim(75,100)
ax.set_ylim(-20,20)
ax.set_xlabel("mean nadir SpO2 (%)")
ax.set_ylabel("1minSTS - 6MWT nadir SpO2 (%)")
plt.show()

#Repdoruction of Figure 2b
fig, ax = plt.subplots()
sm.graphics.mean_diff_plot(df_data['HR Post'],df_data['HR post '], ax = ax)
ax.set_xlim(60,160)
ax.set_ylim(-40,40)
ax.set_xlabel("mean end-test pulse rate (beats/minute)")
ax.set_ylabel("1minSTS - 6MWT mean end-test pulse rate (beats/minute)", fontsize = 8)
plt.show()

#Repdoruction of Figure 2c
fig, ax = plt.subplots()
sm.graphics.mean_diff_plot(df_data['Borg Dyspnoea Post'],df_data['BORG Post'], ax = ax)
ax.set_xlim(0,10)
ax.set_ylim(-8,8)
ax.set_xlabel("mean end-test dyspnoea (0 to 10)")
ax.set_ylabel("1minSTS - 6MWT mean end-test dyspnoea (0 to 10)", fontsize = 8)
plt.show()


#Repdoruction of Figure 2d
fig, ax = plt.subplots()
sm.graphics.mean_diff_plot(df_data['Leg Fatigue Post (VAS)'].replace(to_replace = "-", value = np.nan),df_data['Leg Fatigue Post (VAS).1'], ax = ax)
ax.set_xlim(0,10)
ax.set_ylim(-8,8)
ax.set_xlabel("mean end-test leg fatigue (0 to 10)")
ax.set_ylabel("1minSTS - 6MWT mean end-test leg fatigue (0 to 10)", fontsize = 8)
plt.show()

#Reproduction of Figure 3
x = df_data["Number of STS"]
y = df_data["Distance"]
X = sm.add_constant(x)
model = sm.OLS(y, X).fit()
pred = model.get_prediction(X)
pi = pred.summary_frame(alpha=0.05)

fig, ax = plt.subplots()
ax.scatter(df_data["Number of STS"],df_data["Distance"])
ax.plot(df_data["Number of STS"],pi['obs_ci_lower'])
ax.plot(df_data["Number of STS"],pi['obs_ci_upper'])
ax.set_xlim(0,60)
ax.set_ylim(0,800)
ax.set_xlabel("Transitions achieved during 1minSTS (n)")
ax.set_ylabel("6-minute walk distance (m)")
plt.show()

#Reproduction of linear regression statistics: read from OLS summary report:
print(model.summary())

#Reproduction of reported difference results (also with signficance testing):
df_abstract = pd.DataFrame(columns = ["statistic","nadir SpO2","end-test pulse rate","dyspnoea","leg fatigue",'1 minute SpO2','1 minute pulse'])
df_abstract["statistic"] = ('mean','CI','test statistic','p-value')
df_abstract["nadir SpO2"] = ((df_data['SpO2 Nadir'] - df_data['SpO2 Nadir.1']).mean(),
                             sms.DescrStatsW(df_data['SpO2 Nadir'] - df_data['SpO2 Nadir.1']).tconfint_mean(),
                             ttest_ind(df_data['SpO2 Nadir'],df_data['SpO2 Nadir.1'])[0],
                             ttest_ind(df_data['SpO2 Nadir'],df_data['SpO2 Nadir.1'])[1]
                             )
df_abstract["end-test pulse rate"] = ((df_data['HR Post'] - df_data['HR post ']).mean(),
                             sms.DescrStatsW(df_data['HR Post'] - df_data['HR post ']).tconfint_mean(),
                             ttest_ind(df_data['HR Post'],df_data['HR post '])[0],
                             ttest_ind(df_data['HR Post'],df_data['HR post '])[1]
                             )
df_abstract["dyspnoea"] = ((df_data['Borg Dyspnoea Post'] - df_data['BORG Post']).mean(),
                             sms.DescrStatsW(df_data['Borg Dyspnoea Post'] - df_data['BORG Post']).tconfint_mean(),
                             ttest_ind(df_data['Borg Dyspnoea Post'],df_data['BORG Post'])[0],
                             ttest_ind(df_data['Borg Dyspnoea Post'],df_data['BORG Post'])[1]
                             )
df_abstract["leg fatigue"] = ((df_data['Leg Fatigue Post (VAS)'].replace(to_replace = "-", value = np.nan) - df_data['Leg Fatigue Post (VAS).1']).dropna().mean(),
                             sms.DescrStatsW((df_data['Leg Fatigue Post (VAS)'].replace(to_replace = "-", value = np.nan) - df_data['Leg Fatigue Post (VAS).1']).dropna()).tconfint_mean(),
                             ttest_ind(df_data['Leg Fatigue Post (VAS)'].replace(to_replace = "-", value = np.nan).dropna(),df_data['Leg Fatigue Post (VAS).1'].dropna())[0],
                             ttest_ind(df_data['Leg Fatigue Post (VAS)'].replace(to_replace = "-", value = np.nan).dropna(),df_data['Leg Fatigue Post (VAS).1'].dropna())[1]
                             )
df_abstract["1 minute SpO2"] = (((df_data['SpO2 at 1 minute'] - df_data['SpO2 Nadir']).dropna()).mean(),
                             sms.DescrStatsW((df_data['SpO2 at 1 minute'] - df_data['SpO2 Nadir']).dropna()).tconfint_mean(),
                             ttest_ind(df_data['SpO2 at 1 minute'].dropna(), df_data['SpO2 Nadir'].dropna())[0],
                             ttest_ind(df_data['SpO2 at 1 minute'].dropna(), df_data['SpO2 Nadir'].dropna())[1]
                             )
HELP_df = pd.concat([df_data['HR at 1 minute'].drop(62) ,df_data['HR Post'].drop(62)],axis = 1).dropna()
HELP_df['HR at 1 minute'] = pd.to_numeric(HELP_df['HR at 1 minute'])
df_abstract["1 minute pulse"] = (((df_data['HR at 1 minute'].drop(62) - df_data['HR Post'].drop(62)).dropna()).mean(),
                             sms.DescrStatsW((df_data['HR at 1 minute'].drop(62) - df_data['HR Post'].drop(62)).dropna()).tconfint_mean(),
                             ttest_ind(HELP_df['HR at 1 minute'],  HELP_df['HR Post'])[0],
                             ttest_ind(HELP_df['HR at 1 minute'],  HELP_df['HR Post'])[1]
                             )

df_data['oxygen'] = True
df_data.loc[df_data['On LTOT (1=Yes, 2=No)'] == 2, 'oxygen'] = False

df_data['diffSpO2'] = df_data['SpO2 Nadir'] - df_data['SpO2 Nadir.1']
model_SpO2 = smf.ols("diffSpO2 ~ C(oxygen)", data=df_data).fit()
anova_table_SpO2 = sm.stats.anova_lm(model_SpO2, typ=2)

df_data['diffpulse'] = df_data['HR Post'] - df_data['HR post ']
model_pulse = smf.ols("diffpulse ~ C(oxygen)", data=df_data).fit()
anova_table_pulse = sm.stats.anova_lm(model_pulse, typ=2)

#Reproduction of kappa
Pre = (df_Table2['Total'][0] * df_Table2['Mild'][3] + df_Table2['Total'][1] * df_Table2['Moderate'][3] + df_Table2['Total'][2] * df_Table2['Severe'][3]  ) / n / n
Pra = (df_Table2['Mild'][0] + df_Table2['Moderate'][1] + df_Table2['Severe'][2]) / n
kappa = (Pra - Pre) / (1 - Pre)
kappa_se = np.sqrt(Pra * (1-Pra) / (n * pow(1-Pre,2)))
kappa_CI_lower = kappa - 1.96 * kappa_se
kappa_CI_upper = kappa + 1.96 * kappa_se
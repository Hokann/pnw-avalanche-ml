# Progress Report

## Instructions
Project progress report requirement:

Maximum 3 pages report prepared according to ACM conference paper templateLinks to an external site. (You can find the Word and LaTex template there, please use the two-column conference one) and submitted by the deadline in PDF format. If you need space for supplementary materials to be included, please use APPENDIX.

Show the progress you have made. It includes but not limited to - change of project topic, data preprocessing work, project initial design, how your design is differentiated from all other related existing work, flowchart/pseudo-code of the system/method, implementation of one of the ML/DM methods (not limited to the ones in class), and etc.

Show your plan towards the final paper.

Your report should be concise and focusing on what you have done so far. Your report will be graded based on the amount of work and format of the paper. Please read as many ML/AI scientific papers as possible before you start writing (look at papers published on top ML/AI conferencesLinks to an external site.), so you can have an idea of what a ML/AI scientific paper should look like. 

1 minute flash show of your progress report will be in the class.

## Ideas

- discuss the data I have, the preprocessing work, the amount of data
- data alignment (weather data -> next day's avalanche forecast)
  -   - Weather features from Nov 24 → Avalanche danger label for Nov 
  25
  - Weather features from Nov 25 → Avalanche danger label for Nov 
  26

  This creates the proper 1-day lag relationship where:
  - X (features): Weather conditions on day N
  - y (label): Avalanche danger rating for day N+1

  Why this works:
  1. Realistic prediction: Using past weather to predict future
  avalanche conditions
  2. Operational accuracy: Matches how forecasters actually work
  (analyze today's data, predict tomorrow's danger)
  3. No data leakage: Prevents using future information to predict
   the past
- discussing challenges with elevation/weather station locations
- EDA work, finding relevant features

- plan

- algorithm(s) to test/tested
- HP tuning
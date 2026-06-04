# DRL_assignment


MAB changes:
1. Adding step_reward_history (To fix Q3 Stability)
The Bug: Your original code calculated stability by looking at reward_history. But reward_history was tracking the cumulative total (e.g., 1, 2, 3.5, 4.5...). A cumulative total always goes up, so measuring its fluctuation (standard deviation) is mathematically meaningless—it just measures how fast the line is growing.

Why it was needed: To answer Q3 correctly, we had to measure the fluctuation of the immediate reward at each step (e.g., 1, 1, 0, 1.5, 0...). So, we created a new variable called step_reward_history to track the exact reward earned on that specific turn.

2. Adding selection_history (To fix Q2 Convergence)
The Bug: For Q2, your code was trying to find out which medicine was most prescribed at step 100, step 200, etc. But it was looking at arm_counts. The problem is arm_counts only stores the final total at the very end of the 1,000 patients. So when you asked it "what was the best at step 100?", it gave you the answer for step 1000.

Why it was needed: We had to create selection_history (a list that records exactly which medicine was pulled on turn 1, turn 2, turn 3...). This allowed us to effectively "time travel" and slice the list at step 100 to see what the algorithm was actually thinking at that exact moment.

3. Splitting clinical_outcome and utility_score in the Update function
The Bug: The assignment instructions had a very strict rule: "Use clinical_outcome to update bandit statistics; use utility_score to compute cumulative reward." Your original code was taking the utility_score (which is modified by patient severity) and feeding it back into the algorithm's learning base.

Why it was needed: We had to change the update() function parameters to accept both variables separately. This way, the algorithm learns the true success rate of the medicine (clinical_outcome), but the hospital's overall score still reflects the patient's severity (utility_score).






DP changes

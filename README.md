# Team Information

**Course:** _[fill your course code and name]_

**Semester:** Semester _[1|2]_, _[year]_

**Instructor:** _[name of your instructor]_

**Team name:** _[replace this with team name in plan text]_

**Team members:**

* Student 1's Student number - Full Name - Student email - Student Github id
* Student 2's Student number - Full Name - Student email - Student Github id
* Student 3's Student number - Full Name - Student email - Student Github id

Replace the lines above with the correct details of members. Delete or add lines as needed.

Student numbers should just be the **numbers**.

## Strategy Overview

We field two complementary agents that share core tools: A* pathing, probabilistic enemy beliefs, risk maps, opportunistic food detours, and anti-stuck escapes—but specialize their goals.

Overall approach: start balanced, then dynamically switch roles based on score and threat. When ahead, we tighten defense (defender holds clusters/border; attacker can drop to defense mode). When behind, offense becomes greedier toward dense food and power pellets while defense chases carriers more aggressively. Both agents coordinate by avoiding duplicate targets, prioritizing carriers near exits, and using quick detours only when safe to squeeze extra value.

### DefensiveAgent
- Territory-only A*: movement is restricted to our half to hold ground.
- Belief tracking: fuses noisy distances with diffusion to localize unseen opponents; missing-food events also spawn inferred invaders.
- Threat grading: prioritizes invaders by carried food and distance to boundary exits; instant kill if adjacent.
- Food-cluster defense: clusters defended pellets by density and border proximity; dense clusters raise priority.
- Role assignment with teammate awareness:
  - Guard Cluster: sit near boundary-facing pellet of densest cluster; intercept invaders within 6 steps.
  - Guard Border: hold high-density boundary segment and pick off approachers.
  - Chase Carriers: pursue food-carrying invaders or fresh eaten-food signals; fallback border patrol to avoid idling.
  - Patrol/Secondary Guard: cover secondary clusters or roam frontier if low threat.
- Capsule/entrance blocking: if not winning, block capsules/frontier food when threatened; chooses threats it can reach faster than teammate.
- Scared handling: if scared, run from active ghosts; otherwise opportunistically attack.
- Recovery: if it crosses midline, returns to boundary, possibly scooping safe nearby food en route.

### OffensiveAgent
- Aggression by score:
  - Winning: safer, may switch to defense mode on our side.
  - Drawing: balanced risk.
  - Losing: higher risk, favors dense food clusters.
- Safe A*: treats active ghosts and adjacent tiles as blocked; uses risk map (from enemy beliefs) to avoid unseen defenders.
- Ghost handling: chases nearby scared ghosts for value; when chased with food, prefers power pellets it can reach before ghosts.
- Food targeting: scores food by distance, local density, and safety (risk map + ghost proximity); prefers clusters when winning/losing, nearest safe when drawing; always takes very close safe food.
- Return logic: decides to bank based on score state, carried food, and visible/inferred danger; may take small safe detours for nearby pellets while returning.
- Boundary entry: adapts push based on ghost visibility and “front clear” heuristic.
- Anti-stuck: tracks recent positions; if oscillating, jumps to a far boundary escape target.
- Defensive mode when winning and not scared: patrols our side, chases invaders with interception/blocking logic similar to the defender but using full-map A*.

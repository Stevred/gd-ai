# v5.0.0

- Fixed: some tested jumps were ignored, repeating the same run
- Fixed: better runs could not correct an old lesson
- Fixed: watching could undo a beaten level
- Fixed: practice mode could spoil a saved path
- Fixed: failed timings were repeated after a restart
- A damaged memory file is rebuilt

# v4.0.0

- New brain: a small neural network shared by all levels
- Sees only the layout, never decoration
- Starts out taught to jump spikes
- Can sight read new parts
- Timing tests now look different from each other
- Fixed: memory jumping just before a tested jump
- Fixed: Forget could erase shared memory
- Fixed: saving, green bar overlap, "try" renamed to "Attempt"

# v3.0.1

- When stuck, tries every jump timing in order first
- Memory no longer jumps just before a jump being tested

# v3.0.0

- Six techniques that it switches between when stuck
- Remembers failed experiments between sessions
- Saves more often, and when you pause
- Adds newly seen situations even while following its path
- Fixed the progress bar overlapping the text
- "try" is now "Attempt"

# v2.2.0

- One shared memory (brain.txt) used on every level
- Panel shows what the AI sees and thinks
- Every attempt tests something different
- After winning, looks for a path with fewer jumps
- Carries over 2.0 level progress
- Rough memory helps in situations not seen in detail
- After winning, also tries moving jumps slightly
- Fixed: Forget could erase the shared memory

# v2.0.0

- New learning method: no random presses, one tested jump at a time
- Goes back and changes an earlier jump when stuck
- WATCH mode to play what it knows without learning
- Red marker where it is stuck
- New info panel: jumps known, ideas tested, times it went back, replay errors
- Speed up to 16x
- Asks before forgetting a level
- Progress from 1.x is not used: levels are learned again

# v1.1.0

- Far less random pressing
- Removes jumps it does not need
- Presses differently in ship, wave and swing
- New progress bar showing how much of the level it has learned
- Shows how long it has been stuck and how many jumps its best run uses

# v1.0.0

- First release
- Learns levels by trial and error and replays the winning run
- Saves progress for each level
- Pause menu buttons: AI on/off, speed 1x to 8x, forget
- On-screen try number and best percentage
- Test mode while the AI plays

# How Voice Guard works, in plain words

## The problem

Scammers can now copy someone's voice from a short clip, for example a video posted online, and use it to call
that person's family: "Grandma, I've been in an accident, I need money now." The FBI and the FTC have both warned
about this. Voice Guard is a tool that listens to a recording, like a voicemail, and gives a second opinion:
does this voice sound like it was made by a computer?

## What the model "hears"

A computer doesn't hear sound the way we do. A recording is just a long list of numbers: 16,000 per second,
each one saying how far the microphone was pushed at that instant.

Voice Guard first cuts off the silence at the start and end (more on why below), then hands the sound to a big
speech model called **wav2vec 2.0**, made by Meta. That model was trained on hundreds of thousands of hours of
people talking, with no labels: it just learned what speech is like, a bit like a child who has heard a lot of
talking before learning to read. It has 25 layers. Each layer turns the sound into a description that is a
little more "about the voice" and a little less "about the raw sound wave".

I take one layer (layer 7) and average it over the whole clip. That gives 1,024 numbers that describe how the
voice sounds. They aren't things with names like "pitch" or "loudness"; they are patterns the big model found
useful for describing speech.

Then a very simple model, **logistic regression**, gives each of those 1,024 numbers a weight, adds them up, and
turns the total into a chance between 0% and 100%. That is the whole decision. The big model is never changed;
only the 1,024 weights are learned. This is why it trains in seconds on a home PC.

Speech generators leave faint traces: slightly too-regular timing, small glitches in how sounds join, or
artefacts in the high frequencies from the part of the generator that builds the final sound wave (the
"vocoder"). People rarely notice them, but the patterns are there in the numbers.

## How it was trained

- **Training data**: ASVspoof 2019, a public research dataset. 25,380 clips: 2,580 real recordings of 20
  people reading sentences in a studio, and 22,800 fakes of the same people made by six different speech
  generators from around 2018–2019.
- **Phone damage**: phone calls throw away a lot of the sound (everything above 4,000 Hz, which is where many
  clues are) and squash it with a codec. So I also made damaged copies of every training clip: lower quality,
  background noise, a mobile-phone codec. The model learns from both clean and damaged copies.
- **Equal weight**: there are 9 fakes for every real clip, so real clips count 9 times as much during training.
  Otherwise the model could get 90% right by always saying "fake".
- **Calibration**: the raw score is turned into a percentage using a separate set of clips (the "dev" set), so
  that "80% chance it's AI" means roughly "8 out of 10 clips that get this score really are AI".

## How it was tested, honestly

The main rule: **choose everything first, test once at the end.** Which layer to use, how strongly to stop the
model from over-fitting, where to put the threshold: all of that was chosen using only the training and dev
sets. The test sets were run once, after that.

To choose settings that work on *new* fake-making systems, I hid two of the six training systems at a time,
trained on the other four, and checked how well the model caught the two it had never heard. The setting that
did best on "never heard before" fakes won.

Then three test sets the model had never touched:

1. **ASVspoof 2019 eval**: 24,000 clips, different speakers, 13 fake-making systems, 11 of them new to the model.
2. **ASVspoof 5**: 12,159 clips from newer systems (2023–24), including voice-cloning tools like the ones
   scammers use, recorded on home microphones, and many passed through real codecs.
3. **In-the-Wild**: 6,000 clips of politicians and celebrities, half real, half real deepfakes posted online.

And phone versions: the same clips passed through a simulated landline, mobile call, and noisy mobile call.

The key number is the **equal error rate (EER)**: tune the threshold until "fakes missed" and "real voices
wrongly flagged" are equally common; that common error rate is the EER. 0% is perfect, 50% is a coin toss.

| Test | Simple baseline | Voice Guard |
|---|---|---|
| Lab fakes, mostly new systems | 23.3% | 4.0% |
| Newer systems incl. voice cloning | 36.8% | 9.6% |
| Real deepfakes from the internet | 59.7% | 10.1% |
| Lab fakes through a simulated mobile call | 36.2% | 6.8% |

All numbers, with how each one was measured, are in RESULTS.md.

## Where it fails, and why

- **Phone calls.** On a simulated mobile call it only calls about half of the fakes "AI"; on a noisy line it
  misses more than half. Phone codecs throw away exactly the high-frequency detail where many clues live. It
  rarely calls a real voice fake on a phone line, so it fails by being too cautious, not by panicking.
- **Some generators.** It catches only 8% of fakes from Tacotron 2 + WaveRNN, a 2018 text-to-speech system, and
  72% from YourTTS, a free voice-cloning tool (most other systems: 95–100%). My guess, not tested: these systems
  plan the rhythm and pitch of speech in a way that sounds very natural, so the clues are smaller.
- **AI audio compression.** When real speech is squeezed by Encodec (a compressor that is itself a neural
  network), it flags 60–65% of real voices as AI. That makes sense: Encodec rebuilds the sound with a neural
  network, which is close to what a voice generator does.
- **Things never tested**: real phone calls (only simulated ones), my own microphone recordings, languages other
  than English, and the newest paid cloning services.
- **"No signs of AI" isn't "safe".** When most of what it hears is fake, its "real" answers get much less
  trustworthy (in the lab test, where 9 in 10 clips were fake, about half of its "real" answers were wrong).
  And a scam can use a real voice anyway.

## Two surprises worth knowing

**The silence trick.** In ASVspoof 2019, real and fake clips have different amounts of silence at the start and
end. If I don't cut the silence, the lab score gets 14 times better (0.4% error instead of 5.6%), but on real
internet deepfakes nothing improves (41.5% vs 41.8%). The model had learned to measure silence, not voices. That
is why Voice Guard always cuts the silence first.

**The lab can pick the wrong model.** My first model (layers 2–4, clean training) won the in-lab selection and
scored 5.6% in the lab, but 41.8% on internet deepfakes, flagging 98% of real people as fake. Training on
phone-damaged audio and using layer 7 brought that to 10.1%. A later check (done after the results, not used to
choose anything) showed the layer was what mattered most for separating real from fake on new audio, and the
phone training was what kept it from flagging real voices.

---

## Questions an interviewer might ask

**1. How accurate is it?**
It depends a lot on the audio. On clean recordings, the error rate is about 4% on lab fakes and about 10% on newer
cloning tools and real internet deepfakes. On a simulated mobile call it still rarely accuses a real person, but it
only flags about half of the fakes. I would not give a single "accuracy" number, because it would hide that.

**2. How do you know it isn't just memorising the training data?**
Three ways. The test sets have different speakers and mostly different fake-making systems from training. I
chose all settings before running the tests, and ran each test once. And I tested on two completely different
datasets (ASVspoof 5 and In-the-Wild) that were never used for anything else.

**3. What's the biggest weakness?**
Phone audio. Scam calls come through phones, and a phone line throws away a lot of the detail the model uses. On
a noisy simulated mobile line it missed more than half the fakes. I also never tested real phone calls, only
simulated ones.

**4. Why not just train a big neural network from scratch?**
I don't have the data or the computer for it, and it would probably memorise the six training systems. Using a
big pretrained speech model and putting a very simple classifier on top means only 1,024 weights are learned, so
there is much less room to over-fit. It trains in seconds on a home PC.

**5. What would you do next?**
Test on real phone calls (with people who agree to it), add newer cloning tools to the training data (for
example the MLAAD dataset, which needs its terms accepted), and choose settings by holding out a whole different
dataset, since holding out attack systems inside one lab dataset picked the wrong model.

**6. What did you learn that surprised you?**
That a model can look nearly perfect in the lab for the wrong reason. Leaving the silence in gave 0.4% error in the
lab and did nothing on real deepfakes. It had learned to measure silence. And the model that won in the lab was
almost useless on internet audio until I changed the layer and trained on phone-damaged copies.

**7. Could a scammer beat it?**
Yes. Anyone with the model could adjust a fake until it gets past. Some tools already fool it often (it misses
92% of one 2018 system's fakes). That's why the app says it's a second opinion, and why it repeats the FBI advice:
hang up, call back on a number you know, and agree on a family code word.

**8. Where did the data come from, and is it legal to use?**
Three public research datasets with open licences (ODC-By 1.0 and CC BY-SA 4.0), all credited in DATA.md. No
real person's voice was recorded or cloned for this project. The four sample clips in the app come from
ASVspoof 2019, whose licence allows sharing with credit.

**9. How does the online demo work without a server?**
The whole model runs inside the visitor's web browser, so the clip never leaves their device and hosting is free.
Two tricks make it small enough to download (about 140 MB instead of 1.2 GB). First, the app only listens to
layer 7 of the speech network, so the 17 layers above it can be cut off: they never affect the answer. Second,
the numbers inside the network are stored with 8 bits instead of 32, which rounds each one slightly. I didn't
assume the rounding was harmless: I ran the small model on the same test clips as the full one and compared the
answers (RESULTS.md, section 9).

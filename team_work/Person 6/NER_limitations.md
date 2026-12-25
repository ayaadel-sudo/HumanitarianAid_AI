# NER limitations note

Evidence: manual review of 60 random reports (`ner_review_sample.csv`) plus frequency tables over all
26,248 reports. The 60-report sample is small, so the percentages are indicative, not exact.

## Review results (60 reports)
- Locations: 30 extracted in 20 reports; 28 correct, 2 wrong ("RT", "ytimes East Coast Prepares").
- Organizations: 17 extracted; 8 correct, 1 truncated ("Authority Bus Terminal" for Port Authority Bus
  Terminal), 8 wrong.
- Persons: 5 extracted; 2 correct (Udaya Regmi, Liang), 3 wrong (bush, Cam Transfer, miss20thcentury).

## Main error types
1. Places labelled as organizations or people. Examples in the review sample: Uttar Pradesh, DR Congo,
   Tibang, Pitt Street (all ORG). In the frequency tables, places such as Batticaloa, Garissa,
   Andhra Pradesh, Jean Rabel and Dollo Ado showed up as PERSON.
2. Non-entities tagged as entities: a cyclone name (Sidr as ORG), ordinary words (bush as PERSON,
   Rainwater and cassava cuttings as ORG), and in earlier runs words like shelter, jobs and rice.
3. Social-media noise: URL fragments ("https"), the "RT" prefix, hashtags (#miss20thcentury as PERSON)
   and tweet text glued to a place ("ytimes East Coast Prepares"). URLs, hashtags and mentions are not
   cleaned.
4. Missed entities: places and organizations the model does not know, for example "upper west side"
   and #nyc (New York), IFRC (written as "the IFRC's country representative"), and the utility "JCP_L".
   Unnamed places such as "northeastern coast" are not named entities and are not extracted.
5. Disaster-specific and local place names: plain spaCy finds a location in only 28.6% of sampled
   reports against 35.0% with the rule layer, so it misses many Haitian and other local places.
   Street numbers and zones in addresses ("Delmas 57") are not captured, only the place name.
6. Short, translated or ALL-CAPS messages give the model little context; converting ALL-CAPS text to
   title case helps only partly.
7. The data mixes short translated text messages, news-style sentences and tweets, so accuracy is
   uneven across report styles.

## Mitigations applied
Rule layer with place and organization lists, an ignore list for known false positives, removal of
duplicates, and keeping entities out of a second category once counted as a location.
Lists are tuned to this dataset and will not generalize automatically.

## Not done (possible future work)
Cleaning URLs, hashtags and mentions before NER; trying a larger spaCy English model; a larger
hand-checked evaluation set to measure precision and recall properly.

## Recommendation
Use locations as the main NER signal in the final summary, organizations as supporting context,
and persons only as an optional extra. NER is entity extraction and is not a substitute for the
need classification done by the classifiers.

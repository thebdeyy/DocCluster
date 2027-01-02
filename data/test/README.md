# 64 article clustering benchmark

`doccluster_test_articles_64_labeled.csv` contains the 64 articles from
`tests/doccluster_test_articles_64.txt`, split into title and body and given
provisional category labels. The labels follow the eight consecutive themes in
the source file, with eight documents per theme:

- Environment & Energy
- Digital Technology
- Business & Economy
- Sports
- Health
- Education
- Transport & Infrastructure
- Agriculture & Food

Import the CSV from Documents, set K to 8, and run once with each text
representation. Category labels stay out of the clustering input; the results
show Adjusted Rand and Normalized Mutual Information only as evaluation scores.
These labels are a hand-authored benchmark and some articles touch neighboring
topics, so review the assignments as well as the scores.

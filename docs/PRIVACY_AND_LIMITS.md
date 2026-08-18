# Privacy and interpretation limits

This project processes conversational data, so privacy and interpretation are part of the design rather than a footnote.

## Public implementation safeguards

- obvious emails, URLs, phone-like strings, and long numeric identifiers are redacted;
- user identifiers are converted to HMAC-based pseudonyms;
- synthetic data replaces production messages;
- persona outputs are cluster-level summaries rather than individual profiles;
- clusters below a configurable minimum size are suppressed before persona publication;
- raw usernames and message bundles are not included in the final persona cards;
- research prompts explicitly describe personas as model-generated aggregates.

## Fields intentionally removed

The recovered persona notebook included inferred deposit behavior, VIP potential, age-like energy, and cross-sell hooks. Those fields are not required to demonstrate the engineering and can encourage overconfident or manipulative interpretation. The public version focuses on communication style, feature preferences, support needs, and product-research questions.

## Interpretation limits

- KMeans always creates clusters, even when the underlying groups are weak.
- LLM summaries can exaggerate patterns or repeat biases in the source messages.
- A persona is not evidence that every member of a cluster behaves the same way.
- Sentiment labels do not explain why a user feels a certain way.
- Product decisions should be checked against message examples, surveys, experiments, and human review.

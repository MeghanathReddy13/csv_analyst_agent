# csv_analyst_agent

A conversational CSV data-analyst agent built with the Mistral Agents SDK.

Give it a Google Drive link to a CSV file and ask questions about it in plain
language. It retrieves the file through your Google Drive connection and
answers with fixed tools — load, describe columns, filter rows, and
group-by aggregates — with no arbitrary code execution. Sessions are
conversational and durable, so follow-ups in the same conversation reuse the
loaded file and prior discussion.

Deployed on Mistral Cloud as the managed deployment `csv-analyst`, reachable
from Vibe by name.

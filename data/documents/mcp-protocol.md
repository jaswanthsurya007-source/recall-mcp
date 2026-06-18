# The Model Context Protocol (MCP)

MCP is an open standard for connecting AI assistants to external tools and data
sources. It lets a model like Claude call functions, read resources, and use
prompts that live outside the model itself.

## Core concepts

- **Tools**: functions the model can call to take actions or fetch data, such as
  searching a database or sending an email.
- **Resources**: read-only data the model can load into context, like files.
- **Prompts**: reusable prompt templates the server offers to the client.

## Client and server

An MCP *server* exposes tools and data. An MCP *client* (such as Claude Desktop
or Claude Code) connects to servers and lets the model use what they offer. A
single client can connect to many servers at once.

## Transport

Servers commonly communicate over stdio (standard input/output) for local use,
or over HTTP for remote use. The protocol itself is built on JSON-RPC messages.

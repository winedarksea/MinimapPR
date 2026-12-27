// Stands in for /ws/live: the test sends events and can close or refuse the connection.
class LiveSocketDouble {
  constructor() {
    this.connections = new Set();
    this.received = [];
    this.refused = false;
  }

  accept(socket) {
    if (this.refused) {
      socket.close({ code: 1013 });
      return;
    }
    this.connections.add(socket);
    socket.onMessage((message) => this.received.push(JSON.parse(message)));
    socket.onClose(() => this.connections.delete(socket));
  }

  /** Sends one live event to the page; fails when the page is not connected. */
  send(event) {
    if (!this.connections.size) throw new Error("The page has no open /ws/live connection");
    this.connections.forEach((socket) => socket.send(JSON.stringify(event)));
  }

  /** Drops the connection; with `refuse` the page cannot reconnect until `allow()`. */
  async drop({ refuse = false } = {}) {
    this.refused = refuse;
    const open = [...this.connections];
    this.connections.clear();
    await Promise.all(open.map((socket) => socket.close({ code: 1012 })));
  }

  allow() {
    this.refused = false;
  }
}

module.exports = { LiveSocketDouble };

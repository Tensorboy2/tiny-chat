const STATUS_NOTE = {
  stopped: 'Stopped.',
  length: 'Reached the end of the context window.',
};

export default function Message({ message, selectedIndex, onSelect }) {
  if (message.role === 'user') {
    return (
      <div className="msg user">
        <p>{message.text}</p>
      </div>
    );
  }

  const streaming = message.status === 'streaming';
  return (
    <div className="msg assistant">
      <p className="tokens">
        {message.pieces.map((piece, i) => (
          <span
            key={i}
            className={i === selectedIndex ? 'tok selected' : 'tok'}
            onClick={() => onSelect(i)}
          >
            {piece}
          </span>
        ))}
        {streaming && <span className="cursor" aria-hidden="true" />}
      </p>
      <p className="meta">
        {message.truncated && 'Your message was shortened to fit. '}
        {message.forgotten > 0 && 'The start of the conversation no longer fits in its memory. '}
        {STATUS_NOTE[message.status]}
        {!streaming && message.tokensPerSecond > 0 && (
          <span>
            {' '}
            {message.pieces.length} tokens · {message.tokensPerSecond.toFixed(0)} tokens/s
          </span>
        )}
      </p>
    </div>
  );
}

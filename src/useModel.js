import { useCallback, useEffect, useReducer, useRef } from 'react';

const initial = {
  status: 'loading', // loading | ready | generating | error
  loaded: 0,
  total: 0,
  info: null,
  error: null,
  messages: [],
};

let nextId = 1;

function update(messages, id, fn) {
  return messages.map((m) => (m.id === id ? fn(m) : m));
}

function reducer(state, action) {
  switch (action.type) {
    case 'progress':
      return { ...state, loaded: action.loaded, total: action.total };
    case 'timeout':
      return state.status === 'loading'
        ? { ...state, status: 'error', error: 'The model did not finish loading. Try reloading the page, or a recent version of Chrome or Firefox.' }
        : state;
    case 'ready':
      return { ...state, status: 'ready', info: action.info };
    case 'error':
      return { ...state, status: state.info ? 'ready' : 'error', error: action.message };
    case 'ask':
      return {
        ...state,
        status: 'generating',
        error: null,
        messages: [
          ...state.messages,
          { id: action.userId, role: 'user', text: action.prompt },
          { id: action.id, role: 'assistant', text: '', pieces: [], steps: [], context: [], status: 'streaming' },
        ],
      };
    case 'start':
      return {
        ...state,
        messages: update(state.messages, action.id, (m) => ({ ...m, context: action.context, truncated: action.truncated })),
      };
    case 'token':
      return {
        ...state,
        messages: update(state.messages, action.id, (m) => ({
          ...m,
          text: action.text,
          pieces: [...m.pieces, action.piece],
          steps: [...m.steps, action.step],
        })),
      };
    case 'end-token':
      return {
        ...state,
        messages: update(state.messages, action.id, (m) => ({ ...m, steps: [...m.steps, action.step] })),
      };
    case 'done':
      return {
        ...state,
        status: 'ready',
        messages: update(state.messages, action.id, (m) => ({
          ...m,
          status: action.reason,
          tokensPerSecond: action.tokensPerSecond,
        })),
      };
    case 'clear':
      return { ...state, messages: [] };
    default:
      return state;
  }
}

export function useModel() {
  const [state, dispatch] = useReducer(reducer, initial);
  const worker = useRef(null);

  useEffect(() => {
    const w = new Worker(new URL('./model/worker.js', import.meta.url), { type: 'module' });
    w.onmessage = ({ data }) => dispatch(data);
    // Module-worker load failures arrive as an ErrorEvent without a message in some browsers.
    w.onerror = (e) => {
      e.preventDefault();
      dispatch({ type: 'error', message: e.message || 'The model worker failed to start.' });
    };
    w.postMessage({ type: 'load', base: import.meta.env.BASE_URL });
    worker.current = w;
    const watchdog = setTimeout(() => dispatch({ type: 'timeout' }), 60_000);
    return () => {
      clearTimeout(watchdog);
      w.terminate();
    };
  }, []);

  const ask = useCallback((prompt, { temperature, topK }) => {
    const id = nextId++;
    dispatch({ type: 'ask', id, userId: nextId++, prompt });
    worker.current.postMessage({ type: 'generate', id, prompt, temperature, topK });
    return id;
  }, []);

  const stop = useCallback(() => worker.current?.postMessage({ type: 'stop' }), []);
  const clear = useCallback(() => dispatch({ type: 'clear' }), []);

  return { ...state, ask, stop, clear };
}

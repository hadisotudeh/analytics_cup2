export default function({data, parentElement, setTriggerValue}) {
  parentElement.innerHTML = data.html;
  const frame = parentElement.querySelector('iframe');
  const navigate = event => {
    if (event.source === frame.contentWindow &&
        event.data?.type === 'defense-example-navigation' &&
        [-1, 1].includes(event.data.direction)) {
      setTriggerValue('navigate', event.data.direction);
    }
  };
  window.addEventListener('message', navigate);
  return () => window.removeEventListener('message', navigate);
}

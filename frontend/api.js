export async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error || `Не удалось выполнить запрос (${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return data;
}

export function post(path, data, signal) {
  const multipart = data instanceof FormData;
  return request(path, {
    method: 'POST', signal, body: multipart ? data : JSON.stringify(data),
    headers: multipart || data === undefined ? undefined : {'Content-Type': 'application/json'},
  });
}

export function photoForm(file, fields = {}) {
  const form = new FormData();
  form.append('file', file);
  Object.entries(fields).forEach(([name, value]) => form.append(name, value));
  return form;
}

export async function waitFor(read, isRunning, onUpdate) {
  let value = await read();
  onUpdate?.(value);
  while (isRunning(value)) {
    await new Promise(resolve => setTimeout(resolve, 700));
    value = await read();
    onUpdate?.(value);
  }
  return value;
}

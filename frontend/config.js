// URL del backend: el dominio estático reservado en la cuenta de ngrok, que es
// el que expone el contenedor cuando la demo corre desde internet.
//
// En local el backend se sirve a sí mismo el frontend (mismo origen), así que
// cablear el dominio de ngrok haría que `localhost` saliera a internet y
// volviera por el túnel: andaría, pero las latencias medidas dejarían de ser
// las del backend. De ahí el caso aparte.
window.LSA_CONFIG = {
  backend: ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname)
    ? ""
    : "https://freeing-harmless-senator.ngrok-free.dev",
};

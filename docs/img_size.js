// Lee ancho y alto de un PNG desde su cabecera IHDR
exports.imageSize = (buf) => ({ width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) });

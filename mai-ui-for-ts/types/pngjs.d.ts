// Type declarations for pngjs

declare module 'pngjs' {
  class PNG extends NodeJS.EventEmitter {
    constructor(options?: { width: number; height: number; alpha?: boolean; fill?: boolean });
    width: number;
    height: number;
    data: Buffer;
    gamma: number;
    readable: boolean;
    writable: boolean;
    alpha: boolean;

    pack(): PNG;
    parse(data: Buffer | Uint8Array | ArrayBuffer, callback?: (err: Error | null, data: PNG) => void): PNG;
    write(data: Buffer | Uint8Array): boolean;
    end(data?: Buffer | Uint8Array): void;

    static sync: {
      write(image: PNG): Buffer;
      read(buffer: Buffer | Uint8Array): PNG;
    };
  }

  function parse(buffer: Buffer | Uint8Array | ArrayBuffer): PNG;

  export = PNG;
}

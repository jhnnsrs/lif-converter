# CHANGELOG

<!-- version list -->

## v2.2.0 (2026-12-28)

### Build System

- Lock mikro 17.3 and kanne 2.8
  ([`00d60b0`](https://github.com/jhnnsrs/lif-converter/commit/00d60b03c1d9cac1561ac1ce030751fb8d1d4a78))

### Features

- A counting detector's values are in photons
  ([`fd86cfd`](https://github.com/jhnnsrs/lif-converter/commit/fd86cfdf38da2e9c8518c9f0a80356cb411aa5fc))


## v2.1.1 (2026-12-28)

### Bug Fixes

- A part without an identifier has an empty list of them
  ([`fdc6f4f`](https://github.com/jhnnsrs/lif-converter/commit/fdc6f4f237fd72f33737722a4af85715e2869494))


## v2.1.0 (2026-12-26)

### Build System

- Needs the mikro client 17.2, which keeps a file's header with the file
  ([`56c6c8c`](https://github.com/jhnnsrs/lif-converter/commit/56c6c8cea7b371b279503efcdd0fe53779890f92))

### Features

- What the file says of itself is kept with the file
  ([`5265c94`](https://github.com/jhnnsrs/lif-converter/commit/5265c94c9066f759f3748f966ab10a74ac2a8b1b))


## v2.0.0 (2026-12-25)

### Build System

- Need the released mikro 17 and arkitekt 19.10
  ([`167d32d`](https://github.com/jhnnsrs/lif-converter/commit/167d32d78e9e67af9a9badbc99de3c75e99f68f5))

### Features

- A dataset is recorded with one instrument, whatever goes through it
  ([`25f4aae`](https://github.com/jhnnsrs/lif-converter/commit/25f4aae61c998a585a610c557c264f8cd960b84b))

- A pinhole's Airy units are stated of it, with the wavelength they are for
  ([`b02bb95`](https://github.com/jhnnsrs/lif-converter/commit/b02bb95d6db6c2f06fdcb77f8022b225988a0a40))

- A pulse rate worked out from the pulse picker says so
  ([`779cd72`](https://github.com/jhnnsrs/lif-converter/commit/779cd72c5c1847077e7a658b96c28a05d0d9346e))

- A pulsed STED laser keeps the delay LAS X wrote of it
  ([`f7f5b23`](https://github.com/jhnnsrs/lif-converter/commit/f7f5b2394cce2c5a153e228d111a52698898412b))

- An autofocus that ran is a routine of the recording, with what it found
  ([`d1c4059`](https://github.com/jhnnsrs/lif-converter/commit/d1c405926145817c2e532a51cfcd137b8370987e))

- An image says once what it was recorded with, and how
  ([`95db9df`](https://github.com/jhnnsrs/lif-converter/commit/95db9dfb261421340a6bb263cdbe851e06afec21))

- What dimmed each laser, a FRAP's bleaching, THUNDER's LEDs and exposures, and deconvolved images
  as results
  ([`d430606`](https://github.com/jhnnsrs/lif-converter/commit/d43060640b09ad339479d0cc66639a2206fd0a76))

- What the makers' data sheets say of a part fills what the file leaves open
  ([`34ff8c0`](https://github.com/jhnnsrs/lif-converter/commit/34ff8c0a255609e4fb122c91965c64d1fe6890ec))

- **recording**: Averaged and accumulated lines say so, and detectors how they worked
  ([`62ac6a2`](https://github.com/jhnnsrs/lif-converter/commit/62ac6a2d2e6d3fa9d0aeafafa6788122754a1436))

### Refactoring

- A measured list says its unit, as in the sibling converters
  ([`665be11`](https://github.com/jhnnsrs/lif-converter/commit/665be1124b92b3c9895df46a60bd69fd95db919e))

### Testing

- The micro sign kanne writes
  ([`60e0bf4`](https://github.com/jhnnsrs/lif-converter/commit/60e0bf4893426406964e1a0ea9f88dadd988ca43))


## v1.3.0 (2026-12-22)

### Bug Fixes

- One field is in one place, dyes keep their names, and what is sent is held against Bio-Formats
  ([`e27cdf6`](https://github.com/jhnnsrs/lif-converter/commit/e27cdf6e6efef898af7c8f92952395d46cbc3bd3))

### Chores

- Lock mikro 16.6
  ([`b2646dd`](https://github.com/jhnnsrs/lif-converter/commit/b2646dd5feb92e79d707f0696111b60042c1a9dd))

### Features

- State what the light of a channel went through
  ([`a55e0a6`](https://github.com/jhnnsrs/lif-converter/commit/a55e0a6406724a658eb2824e4381717a002fb3ef))

### Testing

- A THUNDER widefield file joins the golden set
  ([`53372e9`](https://github.com/jhnnsrs/lif-converter/commit/53372e9f9827f82b01386142add258002b0a1260))


## v1.2.7 (2026-12-18)

### Bug Fixes

- A channel's light path is the state of a content-stored instrument, on arkitekt 19.9, rekuest 19.7
  and mikro 16.2
  ([`3d2ecd2`](https://github.com/jhnnsrs/lif-converter/commit/3d2ecd27edd7fd67d6ac4ef159a358b2deb430ae))


## v1.2.6 (2026-11-25)

### Bug Fixes

- Runs on arkitekt 19
  ([`ba6cdbf`](https://github.com/jhnnsrs/lif-converter/commit/ba6cdbfbbb534dec50dfe4c9b72e80f4e13789eb))


## v1.2.5 (2026-11-24)

### Bug Fixes

- Build on arkitekt 18.5.2, rekuest 18, arkitekt-spec 13 and mikro 14.2
  ([`0f57c97`](https://github.com/jhnnsrs/lif-converter/commit/0f57c975662e182b4a2253ce690fbee59c4ad4b1))


## v1.2.4 (2026-11-16)

### Bug Fixes

- Bloks are self-contained <Blok kind context> trees
  ([`3c3da2e`](https://github.com/jhnnsrs/lif-converter/commit/3c3da2e6da54f9beda8d77ff63467b7912a2114c))

### Build System

- Lock arkitekt 18
  ([`da8bef5`](https://github.com/jhnnsrs/lif-converter/commit/da8bef5c852b11da96f8ee9edce52f5721163dd8))


## v1.2.3 (2026-11-15)

### Bug Fixes

- **deps**: Arkitekt 17 and arkitekt-spec 11
  ([`0784143`](https://github.com/jhnnsrs/lif-converter/commit/0784143a01bfdd43e5d07e02d3f2f4aecaf1ea5a))


## v1.2.2 (2026-11-15)

### Bug Fixes

- **deps**: Rekuest 15.0.1 and arkitekt-runtime 10.0.1
  ([`22d8b99`](https://github.com/jhnnsrs/lif-converter/commit/22d8b99576e78e8fa5bff1750a5eaf89995fcda8))


## v1.2.1 (2026-11-15)

### Bug Fixes

- **deps**: Arkitekt 16, on agent protocol 2
  ([`c870697`](https://github.com/jhnnsrs/lif-converter/commit/c870697328fb2ea174b589f326bbaf4b760a5146))


## v1.2.0 (2026-11-10)

### Features

- The File port requires a .lif or .lof, on arkitekt 14.1.0 and mikro 13.1
  ([`6bfee4c`](https://github.com/jhnnsrs/lif-converter/commit/6bfee4c9bed72214497fff5ddc457f9f0436512c))


## v1.1.6 (2026-11-03)

### Bug Fixes

- Share the world only with images placed along every axis
  ([`28a88f6`](https://github.com/jhnnsrs/lif-converter/commit/28a88f6b87b8ac1b982c59d6123911a79441f528))

### Refactoring

- Adopt Python 3.11 typing (X | None, builtin generics, collections.abc)
  ([`177fe74`](https://github.com/jhnnsrs/lif-converter/commit/177fe746fe5133da2c0177b13862460f61a629d5))


## v1.1.5 (2026-11-01)

### Bug Fixes

- Release an image built on arkitekt 13.0.0
  ([`3e1078a`](https://github.com/jhnnsrs/lif-converter/commit/3e1078a300eed8b3630f16544307fbf4f4a80aca))

### Build System

- Lock arkitekt 13.0.0
  ([`fd04629`](https://github.com/jhnnsrs/lif-converter/commit/fd04629124c79a4de3be309afafb676193cb71f8))


## v1.1.4 (2026-11-01)

### Bug Fixes

- Release an image built on arkitekt 12.1.0
  ([`c8a12c9`](https://github.com/jhnnsrs/lif-converter/commit/c8a12c91e26d5b113430b810085bba87bc602d7f))

### Build System

- Lock arkitekt 12.1.0
  ([`3e6c920`](https://github.com/jhnnsrs/lif-converter/commit/3e6c92072fdf2d9d71b1a075a1f7f88f95a6508f))

### Chores

- The old builds are gone
  ([`bb958a4`](https://github.com/jhnnsrs/lif-converter/commit/bb958a4f1b9f02b598fa9d82131cd18b31a6af7a))


## v1.1.3 (2026-10-28)

### Bug Fixes

- Release an image built on arkitekt 10.0.2
  ([`9be1bd9`](https://github.com/jhnnsrs/lif-converter/commit/9be1bd91263c74660d8569ce9f92e053da21ee08))

### Build System

- Lock arkitekt 10.0.2
  ([`3a72a28`](https://github.com/jhnnsrs/lif-converter/commit/3a72a2874bde9a39e88648e171f4cbc4965be844))


## v1.1.2 (2026-10-28)

### Bug Fixes

- The recorded manifest carries the scopes a run asks for (arkitekt 10.0.2)
  ([`00a8825`](https://github.com/jhnnsrs/lif-converter/commit/00a8825529c4b1386baa7deed927ff485e053d4d))


## v1.1.1 (2026-10-28)

### Bug Fixes

- Record the scopes a run asks for (arkitekt 10.0.1)
  ([`e119b22`](https://github.com/jhnnsrs/lif-converter/commit/e119b2243310c7b7245881b48099c5f5ca3b7c38))


## v1.1.0 (2026-10-28)

### Features

- Ask for the scopes the clients need, on arkitekt 10
  ([`84f4474`](https://github.com/jhnnsrs/lif-converter/commit/84f447486324755592ea2a305b27fb3858418bd0))


## v1.0.0 (2026-10-28)

### Features

- On arkitekt 9 (blok v2, the organization-identifier servers)
  ([`4a02962`](https://github.com/jhnnsrs/lif-converter/commit/4a0296252f8abe0094a48191da4e9ad61c176080))

### Breaking Changes

- Needs a hub with the servers of that wave (rekuest 11, mikro 12, ...).


## v0.1.0 (2026-10-23)

### Build System

- **deps**: Arkitekt 8, mikro 10.1
  ([`22b5f58`](https://github.com/jhnnsrs/lif-converter/commit/22b5f5803b86e4d310b7498d36b44a18fdbf6c42))

### Features

- Acquisition windows, scene snapshots and default scenes
  ([`ae963f7`](https://github.com/jhnnsrs/lif-converter/commit/ae963f7873e8b7f5fb694d1964498a69e97b69c1))


## v0.0.0 (2026-10-21)

- Initial Release

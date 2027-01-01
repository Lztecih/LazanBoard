// Decode only the flat scalar fields consumed by the local Rust engine.
// All memory returned to Rust is copied into its caller-owned buffer.
#import <Foundation/Foundation.h>
#include <math.h>

size_t aoi_decode_message(const uint8_t *input, size_t size, uint8_t *output, size_t capacity) {
  @autoreleasepool {
    @try {
      NSData *data = [NSData dataWithBytes:input length:size];
      id message = [NSJSONSerialization JSONObjectWithData:data options:0 error:NULL];
      if (![message isKindOfClass:NSDictionary.class]) return 0;
      NSDictionary *q = message[@"query"];
      if (![q isKindOfClass:NSDictionary.class] || !q.count || q.count > 2048) return 0;
      NSCharacterSet *safe = [NSCharacterSet characterSetWithCharactersInString:
        @"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._~"];
      NSMutableArray *fields = [NSMutableArray arrayWithCapacity:q.count];
      for (NSString *key in q) {
        if (!key.length || key.length > 128) return 0;
        id value = q[key];
        if ([value isKindOfClass:NSNumber.class]) {
          if (!isfinite([value doubleValue])) return 0;
          value = [value stringValue];
        }
        if (![value isKindOfClass:NSString.class]) return 0;
        NSString *k = [key stringByAddingPercentEncodingWithAllowedCharacters:safe];
        NSString *v = [value stringByAddingPercentEncodingWithAllowedCharacters:safe];
        if (!k || !v) return 0;
        [fields addObject:[NSString stringWithFormat:@"%@=%@", k, v]];
      }
      NSData *result = [[fields componentsJoinedByString:@"&"] dataUsingEncoding:NSASCIIStringEncoding];
      if (!result.length || result.length > capacity) return 0;
      memcpy(output, result.bytes, result.length);
      return result.length;
    } @catch (NSException *err) {
      return 0;
    }
  }
}
